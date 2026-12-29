"""Gauge-invariant spread, overlap maps, and real-space hopping moments.

Layer 3 of :mod:`qten.wannier` (depends only on :mod:`qten.wannier.stencil`).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import torch

from ..geometries import Offset
from ..geometries.transport import (
    GeometryTransport,
    OrbitalEmbedding,
    PeriodicTransport,
    TransportSpec,
    resolve_transport,
)
from ..linalg import (
    atan2,
    divide,
    einsum,
    from_numpy,
    multiply,
    offset,
)
from ..linalg.ops import _align_square_operator
from ..linalg.tensors import Tensor, zeros_like
from ..symbolics import (
    HilbertSpace,
    IndexSpace,
    MomentumBlockSpace,
    MomentumSpace,
    same_rays,
)
from .stencil import (
    NeighborStencil,
    _space_mesh,
    _validate_stencil_arrays,
    build_neighbor_stencil,
)

_UNITARY_TOL = 1e-8
_FOURTH_Q_FLOOR = 1e-30
_FLOAT64 = from_numpy(np.array(0.0, dtype=np.float64), ()).data.dtype


def _shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(int(size) for size in tensor.data.shape)


def _coerce(value: Any, *, like: Tensor | None = None) -> Tensor:
    """Accept a ``Tensor`` or a raw storage tensor and attach symbolic axes.

    A raw storage tensor keeps ``like.dims`` when the shapes match, so a
    symmetry projection that still returns storage stays on the same axes.
    """
    if isinstance(value, Tensor):
        return value
    if isinstance(value, np.ndarray) or not hasattr(value, "shape"):
        raise TypeError(f"Expected a tensor, got {type(value).__name__}.")
    shape = tuple(int(size) for size in value.shape)
    if like is not None and shape == _shape(like):
        return Tensor(data=value, dims=like.dims)
    return Tensor(data=value, dims=tuple(IndexSpace.linear(size) for size in shape))


def _maybe(value: Any, *, like: Tensor | None = None) -> Tensor | None:
    if value is None:
        return None
    return _coerce(value, like=like)


def _projected(project: Any, field: Tensor) -> Tensor:
    if project is None:
        return field
    return _coerce(project(field), like=field)


def _scalar(value: float) -> Tensor:
    return from_numpy(np.array(value, dtype=np.float64), ())


def _num(value: Any) -> float:
    if isinstance(value, Tensor):
        scalar = value.item()
        if isinstance(scalar, complex):
            raise TypeError(f"Expected a real scalar, got complex {scalar!r}.")
        return float(scalar)
    return float(value)


def _on(tensor: Tensor, like: Tensor) -> Tensor:
    if tensor.data.device != like.data.device:
        return tensor.to_device(like.device)
    return tensor


def _as_float64(tensor: Tensor) -> Tensor:
    tensor = _coerce(tensor)
    if tensor.data.dtype == _FLOAT64:
        return tensor
    return tensor.astype("float64")


def _weight_axes(weights: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(w, w[:, None], w[None, :], w[None, :, None, None])`` built once per solve."""
    weights = _as_float64(weights)
    column = weights.unsqueeze(-1)
    row = weights.unsqueeze(0)
    stencil = row.unsqueeze(-1).unsqueeze(-1)
    return weights, column, row, stencil


def _complex_dtype_for(dtype: Any) -> torch.dtype:
    """Promote real/complex dtypes to their matching complex dtype without phase truncation."""
    if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        return torch.complex64
    return torch.complex128


def _phase_pair(phases: Tensor, dtype: Any) -> tuple[Tensor, Tensor]:
    target = _complex_dtype_for(dtype)
    phase = phases if phases.data.dtype == target else phases.astype(target)
    return phase.unsqueeze(0).unsqueeze(-1), phase.conj().unsqueeze(0).unsqueeze(-2)


def _orbital_positions(space: Any, lattice: Any) -> np.ndarray:
    """Cartesian orbital positions inside one coarse cell."""
    basis = np.array(lattice.basis.evalf(), dtype=float)
    columns = []
    for state in space.elements():
        try:
            fractional = state.irrep_of(Offset).fractional().rep
            tau = np.array(
                [float(fractional[axis, 0]) for axis in range(basis.shape[0])],
                dtype=float,
            )
        except (AttributeError, ValueError, TypeError):
            tau = np.zeros(basis.shape[0])
        columns.append(basis @ tau)
    return np.stack(columns)


def overlap_map(
    coefficients: Tensor,
    b_vectors: np.ndarray,
    positions: np.ndarray,
    neighbors: np.ndarray | Tensor,
) -> Tensor:
    """``M0(k, b) = <u_k | u_{k+b}>`` with the orbital Bloch phase.

    ``coefficients`` has shape ``(n_k, n_orb, n_band)``. The phase is
    ``exp(-i b · tau)``, so a k-independent orbital sits at ``tau``.
    """
    coefficients = _coerce(coefficients)
    k_space, orb_space, _band_space = coefficients.dims
    phase = np.exp(
        -1j * np.asarray(b_vectors, dtype=float) @ np.asarray(positions, dtype=float).T
    )
    if isinstance(neighbors, Tensor):
        neighbor_tensor = _on(neighbors, coefficients)
        neighbor_space = neighbor_tensor.dims[0]
    else:
        table = np.asarray(neighbors)
        neighbor_space = IndexSpace.linear(int(table.shape[0]))
        neighbor_tensor = _on(
            from_numpy(table, (neighbor_space, k_space), dtype="int64"),
            coefficients,
        )
    target_dtype = _complex_dtype_for(coefficients.data.dtype)
    if coefficients.data.dtype != target_dtype:
        coefficients = coefficients.astype(target_dtype)
    weight = from_numpy(
        np.ascontiguousarray(phase), (neighbor_space, orb_space)
    ).astype(target_dtype)
    weight = _on(weight, coefficients)
    moved = coefficients[neighbor_tensor].permute(1, 0, 2, 3)
    return einsum("kam,ba,kban->kbmn", coefficients.conj(), weight, moved)


def _apply_gauge(unitary: Tensor, overlap: Tensor, neighbors: Tensor) -> Tensor:
    """``U(k)^H M0(k, b) U(k+b)``."""
    moved = unitary[neighbors].permute(1, 0, 2, 3)
    return einsum("kij,kbjm,kbmn->kbin", unitary.h(-2, -1), overlap, moved)


def spread_and_gradient(
    unitary: Tensor,
    overlap: Tensor,
    neighbors: Tensor,
    b_vectors: Tensor,
    weights: Tensor,
    *,
    _axes: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Parameter-free spread, ``Omega_I``, centers, and ascent gradient.

    ``r = |M_nn|`` and ``v = r M_nn``. The objective is
    ``Omega = sum_{n,b} w_b [(1 - mean_k r^2) + (1/2) (1 - |mean_k v|^2)]``.
    ``d Omega / d r = -(2 w_b / N_k) r (1 + |mean v| cos Delta phi)``, which
    is never positive. At ``M_nn = 0`` both ``v`` and the phase coefficient
    vanish, so the gradient stays finite without a smoothing width.

    The ascent gradient is ``-(2 / N_k) sum_b w_b (R - R^H)`` with
    ``R_mn = M_mn (M_nn* + c_n* / 2)`` and, for ``r > 0``,
    ``u = M_nn / r`` and ``c* = r (conj(mean v) + Re(conj(mean v) u) conj(u))``.
    ``c* = 0`` when ``r = 0``. ``d Omega = sum_k Re Tr(Delta^H G)`` along
    ``U -> U exp(Delta)``. Centers are the arguments of ``mean v`` and are
    reported only; they do not enter ``Omega``.
    """
    unitary = _coerce(unitary)
    overlap = _coerce(overlap)
    neighbors = _on(_coerce(neighbors), unitary)
    if _axes is None:
        b_vectors = _as_float64(b_vectors)
        _axes = _weight_axes(weights)
    weights, weight_column, weight_row, _weight_stencil = _axes
    mixed = _apply_gauge(unitary, overlap, neighbors)
    diagonal = mixed.diagonal()
    modulus = diagonal.abs()
    weighted = multiply(modulus, diagonal)
    n_k = _shape(unitary)[0]
    mean_v = weighted.mean(dim=0)
    mean_modulus = modulus.square().mean(dim=0)
    amplitude = offset(-mean_modulus, 1.0)
    phase = 0.5 * offset(-mean_v.abs().square(), 1.0)
    omega = multiply(amplitude + phase, weight_column).sum()
    mean_phase = atan2(mean_v.imag(), mean_v.real())
    centers = -(multiply(mean_phase, weight_column).transpose(0, 1) @ b_vectors)
    frobenius = mixed.abs().square().sum(dim=(-1, -2))
    n_band = _shape(unitary)[-1]
    omega_i = multiply(offset(-frobenius, n_band), weight_row).sum() / n_k
    mean_star = mean_v.conj().unsqueeze(0)
    real_part = multiply(mean_star, diagonal).real()
    positive = modulus > 0
    unit_star = positive.where(
        divide(diagonal.conj(), modulus.clamp(min=1e-300)),
        zeros_like(diagonal),
    )
    phase_coeff = multiply(modulus, mean_star) + multiply(real_part, unit_star)
    response = multiply(mixed, (diagonal.conj() + 0.5 * phase_coeff).unsqueeze(-2))
    assembled = response - response.h(-2, -1)
    coeff = (
        _weight_stencil
        if _weight_stencil.data.dtype == assembled.data.dtype
        else _weight_stencil.astype(assembled.data.dtype)
    )
    gradient = -(2.0 / n_k) * multiply(assembled, coeff).sum(dim=1)
    gradient = 0.5 * (gradient - gradient.h(-2, -1))
    return omega, omega_i, centers, gradient


def bond_phases(b_vectors: Tensor, positions: Tensor) -> Tensor:
    """``E(b) = diag(exp(-i b · tau))`` for qten's Bloch gauge.

    A bond whose destination lies in cell ``R`` enters ``H(k)`` as
    ``exp(+i k · R)``. The diagonal ``exp(-i b · tau)`` then makes
    ``E H(k+b) E^H - H(k)`` depend on the physical length
    ``|R + tau_beta - tau_alpha|``. The opposite sign drops ``tau`` and
    treats the in-cell dimer as shorter than the other three nearest bonds.
    """
    b_vectors = _coerce(b_vectors).astype("float64")
    positions = _coerce(positions).astype("float64")
    return (-1j * (b_vectors @ positions.transpose(0, 1))).exp()


def _gauge_hamiltonian(unitary: Tensor, hamiltonian: Tensor) -> Tensor:
    """``U(k)^H H0(k) U(k)``, returned Hermitian."""
    dressed = einsum("kia,kab,kbj->kij", unitary.h(-2, -1), hamiltonian, unitary)
    return 0.5 * (dressed + dressed.h(-2, -1))


def hopping_norm(hamiltonian: Tensor) -> Tensor:
    """``N_H = (1/N_k) sum_k ||H(k)||_F^2``, invariant under ``U(k)``."""
    hamiltonian = _coerce(hamiltonian)
    return hamiltonian.abs().square().sum() / _shape(hamiltonian)[0]


def _mesh_laplacian(
    field: Tensor,
    neighbors: Tensor,
    weights: Tensor,
    phases: Tensor | None = None,
    *,
    _ready: tuple[Tensor, tuple[Tensor, Tensor] | None] | None = None,
) -> Tensor:
    """Covariant difference on an inversion-symmetric stencil.

    ``phases[b, n] = exp(-i b · tau_n)`` transports a neighbor as
    ``E(b) field(k+b) E(b)^H``, which is ``D(b)^H field(k+b) D(b)`` for
    ``D(b) = diag(exp(+i b · tau))``. ``phases is None`` is the cell-periodic
    difference. Equal weights on ``b`` and ``-b`` make the operator
    self-adjoint, so the fourth-moment gradient stays ``[H, Delta L]``.
    """
    field = _coerce(field)
    neighbors = _on(_coerce(neighbors), field)
    if _ready is None:
        work_dtype = (
            _complex_dtype_for(field.data.dtype)
            if phases is not None
            else field.data.dtype
        )
        if field.data.dtype != work_dtype:
            field = field.astype(work_dtype)
        coeff = _weight_axes(weights)[3]
        if coeff.data.dtype != field.data.dtype:
            coeff = coeff.astype(field.data.dtype)
        phase_pair = (
            None
            if phases is None
            else _phase_pair(_on(_coerce(phases), field), field.data.dtype)
        )
    else:
        coeff, phase_pair = _ready
        if phase_pair is not None and not field.data.is_complex():
            field = field.astype(phase_pair[0].data.dtype)
    moved = field[neighbors].permute(1, 0, 2, 3)
    if phase_pair is not None:
        left, right = phase_pair
        moved = multiply(multiply(left, moved), right)
    diff = moved - field.unsqueeze(1)
    lap = multiply(diff, coeff).sum(dim=1)
    return 0.5 * (lap + lap.h(-2, -1))


def characteristic_area(basis: np.ndarray) -> float:
    """``|det A|^{2/D}``, an area built from the coarse-cell volume.

    ``SL(D, Z)`` basis changes preserve the absolute determinant, so the area
    does not depend on the integer frame of the same cell. For example, a
    3x3x3 simple-cubic cell has volume ``27`` and characteristic area ``9``.
    """
    matrix = np.asarray(basis, dtype=float)
    dimension = int(matrix.shape[0]) if matrix.ndim == 2 else 0
    if matrix.ndim != 2 or matrix.shape != (dimension, dimension) or dimension < 1:
        raise ValueError(f"Cell basis must be square, got {matrix.shape}.")
    volume = abs(float(np.linalg.det(matrix)))
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError(f"Cell volume must be positive, got {volume}.")
    return volume ** (2.0 / dimension)


def _positive_area(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"cell_area must be a real number, got {value!r}")
    area = float(value)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError(f"cell_area must be positive and finite, got {area}")
    return area


def _mix_weight(value: float) -> float:
    """Return ``l4_mix`` after checking that it lies in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"l4_mix must be a real number, got {value!r}")
    eta = float(value)
    if not math.isfinite(eta) or eta < 0.0 or eta > 1.0:
        raise ValueError(f"l4_mix must lie in [0, 1], got {value!r}.")
    return eta


def hopping_fourth_and_gradient(
    hamiltonian: Tensor,
    neighbors: Tensor,
    weights: Tensor,
    norm_h: Tensor,
    phases: Tensor | None = None,
    cell_area: float = 1.0,
    l4_mix: float = 0.25,
    _ready: tuple[Tensor, tuple[Tensor, Tensor] | None] | None = None,
) -> tuple[Tensor, Tensor]:
    """Area-scaled elliptic fourth moment and its ascent gradient.

    ``L = Delta^phys H`` and ``e(k) = ||L(k)||_F^2``.
    ``Q2 = mean_k e(k)`` and ``Q4 = sqrt(mean_k e(k)^2)``.
    With ``eta = l4_mix``, ``Q_mix = (1 - eta) Q2 + eta Q4`` and the
    returned value is ``Q_mix / (N_H A_cell)``. The same sweep uses the
    weight ``w(k) = (1 - eta) + eta e(k) / Q4``, one more Laplacian
    ``B = Delta^phys(w L)``, and
    ``G = 2 / (N_k N_H A_cell) [H, B]``. ``eta = 0`` forces ``w = 1``.
    ``Q4 < 1e-30`` returns a zero value and a zero gradient.
    ``phases is None`` drops the sublattice embedding.
    """
    eta = _mix_weight(l4_mix)
    area = _positive_area(cell_area)
    hamiltonian = _coerce(hamiltonian)
    if _ready is None:
        weights = _as_float64(weights)
    norm_h = _coerce(norm_h)
    n_k = _shape(hamiltonian)[0]
    lap = _mesh_laplacian(hamiltonian, neighbors, weights, phases, _ready=_ready)
    energy = lap.abs().square().sum(dim=(-2, -1))
    q4 = math.sqrt(_num(energy.square().sum()) / n_k)
    if not math.isfinite(q4) or q4 < _FOURTH_Q_FLOOR:
        return _scalar(0.0), zeros_like(hamiltonian)
    q2 = _num(energy.mean())
    q_mix = (1.0 - eta) * q2 + eta * q4
    if eta == 0.0:
        weighted = lap
    else:
        field = offset(eta * (energy / q4), 1.0 - eta)
        weighted = multiply(
            field.unsqueeze(-1).unsqueeze(-1).astype(lap.data.dtype), lap
        )
    bilap = _mesh_laplacian(weighted, neighbors, weights, phases, _ready=_ready)
    commutator = hamiltonian @ bilap - bilap @ hamiltonian
    scale = _num(norm_h) * area
    gradient = (2.0 / (n_k * scale)) * commutator
    gradient = 0.5 * (gradient - gradient.h(-2, -1))
    return _scalar(q_mix / scale), gradient


def gauge_invariant_spread(
    target: Tensor,
    *,
    stencil: NeighborStencil | None = None,
    input_kind: Literal["frame", "projector"] = "frame",
    scheme: Literal["marzari_vanderbilt", "shortest_shell"] = "marzari_vanderbilt",
    include_orbital_phase: bool | None = None,
    transport: TransportSpec = None,
    point_group: Any | None = None,
    time_reversal: bool = True,
    require_full_rank: bool = False,
    n_bands: int | None = None,
    check_orthonormal: bool = False,
    chunk_k: int | None = None,
) -> Tensor:
    r"""Evaluate the gauge-invariant Marzari--Vanderbilt or shortest-shell spread ``Omega_I``.

    When ``input_kind="frame"``, computes

    .. math::
        \Omega_I = \sum_{\mathbf{b}} w_{\mathbf{b}} \left(
            N - \frac{1}{N_k} \sum_{\mathbf{k}}
            \|U(\mathbf{k})^\dagger T(\mathbf{k}, \mathbf{b}) U(\mathbf{k}+\mathbf{b})\|_F^2
        \right)

    streaming over neighbors without materializing dense
    ``(N_k, N_orb, N_orb)`` projectors, while preserving PyTorch autograd.
    When ``input_kind="projector"``, evaluates
    ``sum_b w_b (N - (1/N_k) sum_k Re Tr[P(k)^H T(k, b) P(k+b) T(k, b)^H])``.

    See :class:`NeighborStencil` for unit conventions (``length^2`` for MV vs
    dimensionless for ``shortest_shell``) and transport/embedding semantics.
    """
    if not isinstance(target, Tensor):
        raise TypeError(f"target must be a qten Tensor, got {type(target).__name__}.")
    if target.rank() != 3:
        raise ValueError(
            f"gauge_invariant_spread expects a rank-3 Tensor (k, orb, band/orb), got rank {target.rank()}."
        )
    if input_kind not in ("frame", "projector"):
        raise ValueError(
            f"input_kind must be 'frame' or 'projector', got {input_kind!r}."
        )
    if transport is not None and include_orbital_phase is not None:
        raise ValueError(
            "Pass either 'transport' or 'include_orbital_phase', not both."
        )
    if include_orbital_phase is not None and not isinstance(
        include_orbital_phase, bool
    ):
        raise TypeError(
            f"include_orbital_phase must be a bool or None, got {include_orbital_phase!r}"
        )
    if stencil is not None and include_orbital_phase is not None:
        raise ValueError(
            "Cannot specify 'include_orbital_phase' together with a prebuilt 'stencil'."
        )
    if not isinstance(check_orthonormal, bool):
        raise TypeError(f"check_orthonormal must be a bool, got {check_orthonormal!r}")
    if chunk_k is not None:
        if isinstance(chunk_k, bool) or not isinstance(chunk_k, int) or chunk_k < 1:
            raise ValueError(
                f"chunk_k must be a positive int or None, got {chunk_k!r}."
            )
    if n_bands is not None:
        if isinstance(n_bands, bool) or not isinstance(n_bands, int) or n_bands < 1:
            raise ValueError(
                f"n_bands must be a positive int or None, got {n_bands!r}."
            )

    work_tensor = (
        _align_square_operator(target, "gauge_invariant_spread")
        if input_kind == "projector"
        else target
    )
    if not isinstance(work_tensor.dims[1], (HilbertSpace, IndexSpace)):
        raise TypeError(
            "gauge_invariant_spread requires a HilbertSpace or IndexSpace on axis 1, "
            f"got {type(work_tensor.dims[1]).__name__}."
        )

    eff_stencil = (
        build_neighbor_stencil(
            work_tensor,
            work_tensor.dims[1],
            scheme=scheme,
            include_orbital_phase=include_orbital_phase,
            transport=transport,
            point_group=point_group,
            time_reversal=time_reversal,
            require_full_rank=require_full_rank,
        )
        if stencil is None
        else stencil
    )
    if not isinstance(eff_stencil, NeighborStencil):
        raise TypeError(
            f"stencil must be a NeighborStencil or None, got {type(eff_stencil).__name__}."
        )
    if stencil is not None and transport is not None:
        stencil_has_embedding = eff_stencil.orbital_phases is not None or (
            eff_stencil.transport is not None
            and not isinstance(eff_stencil.transport, PeriodicTransport)
        )
        if stencil_has_embedding:
            raise ValueError(
                "Cannot pass 'transport' with a stencil that already carries orbital "
                "phases or non-periodic transport (would double-count or conflict with "
                "stencil geometry)."
            )

    if eff_stencil.momentum_space is not None:
        k_target = work_tensor.dims[0]
        k_stencil = eff_stencil.momentum_space
        if not (type(k_target) is type(k_stencil) and k_target == k_stencil):
            if not isinstance(k_target, (MomentumSpace, MomentumBlockSpace)):
                raise ValueError(
                    "gauge_invariant_spread: target axis 0 does not match stencil momentum_space."
                )
            f_target, lat_target = _space_mesh(k_target)
            f_stencil, lat_stencil = _space_mesh(k_stencil)
            if (
                lat_target != lat_stencil
                or f_target.shape != f_stencil.shape
                or not np.allclose(
                    np.mod(f_target, 1.0),
                    np.mod(f_stencil, 1.0),
                    atol=1e-9,
                    rtol=0.0,
                )
            ):
                raise ValueError(
                    "gauge_invariant_spread: target momentum space does not match "
                    "stencil momentum_space."
                )

    eff_transport: GeometryTransport | None
    use_legacy_phases = False
    if stencil is not None and transport is not None:
        eff_transport = resolve_transport(
            transport,
            work_tensor.dims[1]
            if isinstance(work_tensor.dims[1], HilbertSpace)
            else None,
        )
    elif eff_stencil.transport is not None:
        eff_transport = eff_stencil.transport
    elif eff_stencil.orbital_phases is not None:
        eff_transport = None
        use_legacy_phases = True
    else:
        eff_transport = PeriodicTransport()

    needs_stencil_orb_align = (
        eff_stencil.orbital_space is not None
        and work_tensor.dims[1] != eff_stencil.orbital_space
        and (
            use_legacy_phases
            or (
                eff_transport is not None
                and eff_transport.orbital_space is None
                and not isinstance(eff_transport, PeriodicTransport)
            )
        )
    )
    if needs_stencil_orb_align and eff_stencil.orbital_space is not None:
        if not same_rays(work_tensor.dims[1], eff_stencil.orbital_space):
            raise ValueError(
                "gauge_invariant_spread: orbital axis does not match stencil orbital_space."
            )
        work_tensor = work_tensor.align(1, eff_stencil.orbital_space)
        if input_kind == "projector":
            work_tensor = _align_square_operator(work_tensor, "gauge_invariant_spread")

    data = work_tensor.data
    n_k, n_orb, n_last = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
    if n_k == 0:
        raise ValueError("gauge_invariant_spread requires a non-empty momentum mesh.")
    if input_kind == "frame":
        if n_bands is not None and n_bands != n_last:
            raise ValueError(
                f"n_bands ({n_bands}) must match the frame column count ({n_last})."
            )
    else:
        if n_bands is not None and n_bands > n_orb:
            raise ValueError(
                f"n_bands ({n_bands}) cannot exceed the orbital dimension ({n_orb})."
            )
    _validate_stencil_arrays(
        eff_stencil,
        n_k=n_k,
        n_orb=n_orb,
        check_orbital_phases=use_legacy_phases,
    )

    need_complex = data.is_complex() or (
        eff_transport.requires_complex
        if eff_transport is not None
        else (eff_stencil.orbital_phases is not None)
    )
    calc_dtype = torch.complex128 if need_complex else torch.float64
    work = data if data.dtype == calc_dtype else data.to(dtype=calc_dtype)

    if check_orthonormal:
        if input_kind == "frame":
            gram = torch.matmul(work.mH, work)
            ident = torch.eye(n_last, dtype=calc_dtype, device=work.device)
            ortho_err = float((gram - ident).abs().amax().item())
            if not math.isfinite(ortho_err) or ortho_err > _UNITARY_TOL:
                raise ValueError(
                    f"Input frame is not orthonormal (max |U^H U - I| = {ortho_err:.3e})."
                )
        else:
            herm_err = float((work - work.mH).abs().amax().item())
            idem_err = float((torch.matmul(work, work) - work).abs().amax().item())
            if (
                not math.isfinite(herm_err)
                or not math.isfinite(idem_err)
                or herm_err > _UNITARY_TOL
                or idem_err > _UNITARY_TOL
            ):
                raise ValueError(
                    "Input projector is not Hermitian idempotent "
                    f"(herm_err={herm_err:.3e}, idem_err={idem_err:.3e})."
                )
            if n_bands is not None:
                tr_k = torch.diagonal(work, dim1=-2, dim2=-1).real.sum(dim=-1)
                tr_err = float((tr_k - float(n_bands)).abs().amax().item())
                if not math.isfinite(tr_err) or tr_err > _UNITARY_TOL * max(n_orb, 1):
                    raise ValueError(
                        f"Input projector trace deviates from n_bands={n_bands} by {tr_err:.3e}."
                    )

    nb_tensor = torch.from_numpy(
        np.array(eff_stencil.neighbors, dtype=np.int64, copy=True)
    ).to(device=work.device)
    bound_transport = None
    eb_tensor = None
    if eff_transport is not None:
        if not isinstance(work_tensor.dims[0], (MomentumSpace, MomentumBlockSpace)):
            raise TypeError(
                "gauge_invariant_spread requires a MomentumSpace or MomentumBlockSpace "
                f"on axis 0, got {type(work_tensor.dims[0]).__name__}."
            )
        if isinstance(eff_transport, OrbitalEmbedding):
            bound_emb = eff_transport.bind(
                work_tensor.dims[0],
                work_tensor.dims[1],
                device=work.device,
                dtype=calc_dtype,
            )
            eb_tensor = bound_emb.phases_for(
                eff_stencil.b_vectors, dtype=calc_dtype, device=work.device
            )
        else:
            bound_transport = eff_transport.bind(
                work_tensor.dims[0],
                work_tensor.dims[1],
                device=work.device,
                dtype=calc_dtype,
            )
    elif eff_stencil.orbital_phases is not None:
        eb_tensor = torch.from_numpy(
            np.array(eff_stencil.orbital_phases, dtype=np.complex128, copy=True)
        ).to(dtype=calc_dtype, device=work.device)

    step = n_k if chunk_k is None else chunk_k
    ov_total = torch.zeros((), dtype=torch.float64, device=work.device)
    n_b = int(eff_stencil.weights.shape[0])

    for b_idx in range(n_b):
        w_b = float(eff_stencil.weights[b_idx])
        b_vec = eff_stencil.b_vectors[b_idx]
        eb = eb_tensor[b_idx] if eb_tensor is not None else None
        for k0 in range(0, n_k, step):
            k1 = min(k0 + step, n_k)
            nb_chunk = nb_tensor[b_idx, k0:k1]
            loc = work[k0:k1]
            nbr = work[nb_chunk]
            if bound_transport is not None:
                src_idx = torch.arange(k0, k1, dtype=torch.long, device=work.device)
                if input_kind == "frame":
                    ov = bound_transport.overlap(
                        loc,
                        nbr,
                        b_vec,
                        src_indices=src_idx,
                        dst_indices=nb_chunk,
                    )
                    frob = (
                        ov.real.square().sum() + ov.imag.square().sum()
                        if ov.is_complex()
                        else ov.square().sum()
                    )
                else:
                    nbr_t = bound_transport.transport_operator(
                        nbr,
                        b_vec,
                        src_indices=src_idx,
                        dst_indices=nb_chunk,
                    )
                    frob = (loc.conj() * nbr_t).real.sum()
            elif input_kind == "frame":
                if eb is not None:
                    nbr = nbr * eb.unsqueeze(0).unsqueeze(-1)
                ov = torch.matmul(loc.mH, nbr)
                frob = (
                    ov.real.square().sum() + ov.imag.square().sum()
                    if ov.is_complex()
                    else ov.square().sum()
                )
            else:
                if eb is not None:
                    nbr = (
                        nbr
                        * eb.unsqueeze(0).unsqueeze(-1)
                        * eb.conj().unsqueeze(0).unsqueeze(-2)
                    )
                frob = (loc.conj() * nbr).real.sum()
            ov_total = ov_total + w_b * frob

    if n_bands is not None:
        rank_eff: torch.Tensor | float = float(n_bands)
    elif input_kind == "frame":
        rank_eff = float(n_last)
    else:
        rank_eff = torch.diagonal(work, dim1=-2, dim2=-1).real.sum() / float(n_k)

    weight_sum = float(np.sum(eff_stencil.weights))
    omega_i = weight_sum * rank_eff - ov_total / float(n_k)
    return Tensor(data=omega_i, dims=())


__all__ = [
    "bond_phases",
    "characteristic_area",
    "gauge_invariant_spread",
    "hopping_fourth_and_gradient",
    "hopping_norm",
    "overlap_map",
    "spread_and_gradient",
]
