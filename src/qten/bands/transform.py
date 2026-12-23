"""Crystal-symmetry, band-folding, unfolding, and Cartesian scaling transforms."""

import numpy as np
import sympy as sy
import torch
from collections import OrderedDict
from typing import (
    Callable,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
    overload,
)
from sympy import ImmutableDenseMatrix
from multimethod import multimethod
from ..geometries import (
    AffineSpace,
    BasisTransform,
    InverseBasisTransform,
    Lattice,
    Momentum,
    Offset,
    ReciprocalLattice,
)
from ..geometries.fourier import fourier_transform
from ..linalg._mb_tensor import MomentumBlockTensor
from ..linalg.tensors import Tensor
from ..precision import get_precision_config
from ..symbolics import (
    FuncOpr,
    HilbertSpace,
    MomentumBlockSpace,
    MomentumSpace,
    Opr,
    U1Basis,
    brillouin_zone,
    restructure,
)
from ..symbolics.state_space import (
    _first_indices,
    _void_keys,
)
from ..pointgroups.elements import PointGroupOpr
from ..pointgroups.ops import _point_group_band_blocks
from ..utils.devices import Device
from .sampling import _reciprocal_of_momentum_space


def _basis_states_at_fractional_offset(
    space: HilbertSpace, offset: Offset
) -> tuple[U1Basis, ...]:
    """Return all basis states whose Offset matches the requested fractional site."""
    target = offset.fractional()
    matches = tuple(
        cast(U1Basis, psi)
        for psi in space.elements()
        if cast(U1Basis, psi).irrep_of(Offset) == target
    )
    if not matches:
        raise ValueError(
            f"No basis states found for fractional offset {target!r} in HilbertSpace."
        )
    return matches


def _probe_affine(
    raw_opr: Callable[[Momentum], Momentum],
    recip_lat: ReciprocalLattice,
) -> Tuple[np.ndarray, np.ndarray, ReciprocalLattice]:
    r"""
    Probe *raw_opr* with ``d + 1`` reference momenta to extract its affine
    decomposition
    \(\mathrm{output\_frac} = \mathrm{input\_frac}\, M^{\mathsf{T}} + c\).
    In code, this is represented by the row-vector expression
    `input_frac @ M.T + c`.

    Returns ``(M, c, result_space)`` where *result_space* is the reciprocal
    lattice carried by the output momenta.
    """
    dim = recip_lat.dim
    zero_k = Momentum(rep=ImmutableDenseMatrix([sy.Integer(0)] * dim), space=recip_lat)
    zero_out = raw_opr(zero_k)
    result_space = zero_out.space
    c = np.array([float(zero_out.rep[j, 0]) for j in range(dim)])

    M = np.zeros((dim, dim))
    for i in range(dim):
        e_rep: list[sy.Expr] = [sy.Integer(0)] * dim
        e_rep[i] = sy.Integer(1)
        e_k = Momentum(rep=ImmutableDenseMatrix(e_rep), space=recip_lat)
        e_out = raw_opr(e_k)
        for j in range(dim):
            M[j, i] = float(e_out.rep[j, 0]) - c[j]

    return M, c, result_space


def _momentum_match_indices(
    src: MomentumSpace,
    dest: MomentumSpace,
    transform: Union[np.ndarray, Callable[[Momentum], Momentum]],
    *,
    device: Optional[Device] = None,
) -> Tensor[torch.LongTensor]:
    r"""
    Batch-compute destination indices for a momentum-space mapping via
    integer grid lookup.

    This is the [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace]-specialized counterpart of
    [`match_indices`][qten.symbolics.ops.match_indices]. Instead of evaluating *transform* per element, the
    transformation is applied as a single matrix multiply over all source
    k-points, followed by fractional wrapping and determinant-scaled
    integer snapping (correct for both diagonal and non-diagonal
    boundaries).

    In fractional reciprocal coordinates, affine mappings have the form
    \(\kappa' = M\kappa + c \pmod{1}\). In code, source fractional coordinates are rows, so the matrix product is
    `src_frac @ M.T`, followed by optional `+ c`.
    """
    if src.dim == 0:
        torch_device = device.torch_device() if device is not None else None
        return Tensor(
            data=cast(
                torch.LongTensor,
                torch.tensor([], dtype=torch.long, device=torch_device),
            ),
            dims=(src,),
        )

    src_recip = src.extract(ReciprocalLattice)
    if callable(transform):
        M, c, _ = _probe_affine(transform, src_recip)
    else:
        M, c = transform, None

    src_frac = np.asarray(src.fractional_coords(), dtype=np.float64)
    mapped = src_frac @ np.asarray(M, dtype=np.float64).T
    if c is not None:
        mapped = mapped + np.asarray(c, dtype=np.float64)
    mapped_wrapped = mapped - np.floor(mapped)

    dest_recip = dest.extract(ReciprocalLattice)
    dest_frac = np.asarray(dest.fractional_coords(), dtype=np.float64)
    dest_wrapped = dest_frac - np.floor(dest_frac)
    dest_indices = np.arange(dest.dim, dtype=np.int64)

    # Prefer per-axis diagonal periods over det(boundary) to preserve precision
    # on large 3D meshes; fall back to det(boundary) for sheared cells.
    diag_periods = dest_recip.diagonal_periods
    if diag_periods is not None and len(diag_periods) == mapped_wrapped.shape[1]:
        denoms = np.asarray(diag_periods, dtype=np.float64)
        mod_ints = np.asarray(diag_periods, dtype=np.int64)
    else:
        boundary_np = np.array(
            dest_recip.lattice.boundaries.basis.evalf(),
            dtype=np.float64,
        )
        D = abs(int(round(np.linalg.det(boundary_np))))
        denoms = np.full(mapped_wrapped.shape[1], float(D), dtype=np.float64)
        mod_ints = np.full(mapped_wrapped.shape[1], D, dtype=np.int64)

    mapped_scaled_f = mapped_wrapped * denoms
    dest_scaled_f = dest_wrapped * denoms
    mapped_nearest = np.rint(mapped_scaled_f)
    dest_nearest = np.rint(dest_scaled_f)
    on_grid = np.allclose(
        mapped_scaled_f, mapped_nearest, rtol=0.0, atol=1e-6
    ) and np.allclose(dest_scaled_f, dest_nearest, rtol=0.0, atol=1e-6)

    if on_grid:
        mapped_scaled = np.mod(mapped_nearest.astype(np.int64), mod_ints)
        dest_coords = np.mod(dest_nearest.astype(np.int64), mod_ints)

        def _row_keys(arr: np.ndarray) -> np.ndarray:
            arr_c = np.ascontiguousarray(arr)
            return arr_c.view(
                np.dtype((np.void, arr_c.dtype.itemsize * arr_c.shape[1]))
            )

        src_keys = _row_keys(mapped_scaled).reshape(-1)
        dest_keys = _row_keys(dest_coords).reshape(-1)
        order = np.argsort(dest_keys)
        sorted_dest_keys = dest_keys[order]

        pos = np.searchsorted(sorted_dest_keys, src_keys)
        in_range = pos < sorted_dest_keys.size
        matched = np.zeros_like(in_range, dtype=bool)
        matched[in_range] = sorted_dest_keys[pos[in_range]] == src_keys[in_range]
        if not np.all(matched):
            bad_idx = int(np.flatnonzero(~matched)[0])
            gcoord = tuple(int(x) for x in mapped_scaled[bad_idx])
            raise ValueError(
                f"Source momentum maps to scaled coord {gcoord}, not in destination BZ."
            )
        indices = dest_indices[order[pos]]
    else:
        # Non-grid momenta (e.g. path points): match by exact periodic torus tolerance
        # rather than snapping distinct off-grid coordinates onto the same lattice point.
        indices = np.empty(mapped_wrapped.shape[0], dtype=np.int64)
        tol_match = 1e-8
        for i in range(mapped_wrapped.shape[0]):
            diff = np.abs(dest_wrapped - mapped_wrapped[i])
            torus_diff = np.minimum(diff, 1.0 - diff)
            max_comp = np.max(torus_diff, axis=1)
            hits = np.flatnonzero(max_comp <= tol_match)
            if hits.size == 0:
                raise ValueError(
                    f"Off-grid source momentum {tuple(float(x) for x in mapped_wrapped[i])} "
                    "does not match any destination momentum within tolerance."
                )
            best_hit = int(hits[int(np.argmin(max_comp[hits]))])
            indices[i] = dest_indices[best_hit]

    torch_device = device.torch_device() if device is not None else None
    return Tensor(
        data=cast(
            torch.LongTensor,
            torch.tensor(indices, dtype=torch.long, device=torch_device),
        ),
        dims=(src,),
    )


def _momentum_map(
    kspace: MomentumSpace,
    raw_opr: Callable[[Momentum], Momentum],
) -> MomentumSpace:
    """
    Batch-compute ``kspace.map(lambda k: raw_opr(k).fractional())``.

    *raw_opr* must be the **unwrapped** operator (e.g. ``lambda k: t @ k``).
    Fractional wrapping is applied in bulk via numpy in ``float64`` after the
    linear transformation matrix has been determined by probing with ``d + 1``
    reference momenta. Off-grid momenta retain their exact mapped coordinates
    instead of snapping onto coarse grid points.
    """
    if kspace.dim == 0:
        return kspace

    recip_lat = kspace.extract(ReciprocalLattice)
    dim = recip_lat.dim
    M, c, result_space = _probe_affine(raw_opr, recip_lat)
    lazy_image = _lazy_mapped_momentum_space(kspace, M, c, result_space, dim)
    if lazy_image is not None:
        return lazy_image
    k_frac = np.asarray(kspace.fractional_coords(), dtype=np.float64)
    new_frac = k_frac @ np.asarray(M, dtype=np.float64).T + np.asarray(
        c, dtype=np.float64
    )
    new_frac_wrapped = new_frac - np.floor(new_frac)

    boundary_np = np.array(
        result_space.lattice.boundaries.basis.evalf(),
        dtype=np.float64,
    )
    D = abs(int(round(np.linalg.det(boundary_np))))
    scaled = new_frac_wrapped * float(D)
    nearest = np.rint(scaled)
    if np.allclose(scaled, nearest, rtol=0.0, atol=1e-6):
        grid_ints = np.mod(nearest.astype(np.int64), D)
        new_structure: OrderedDict[Momentum, int] = OrderedDict()
        for i in range(kspace.dim):
            rep = ImmutableDenseMatrix(
                [sy.Rational(int(grid_ints[i, j]), D) for j in range(dim)]
            )
            new_structure[Momentum(rep=rep, space=result_space)] = i
        return MomentumSpace(structure=restructure(new_structure))

    # Off-grid momenta: map each symbolic Momentum directly without grid snapping.
    exact_structure: OrderedDict[Momentum, int] = OrderedDict()
    for i, k_elem in enumerate(kspace.elements()):
        mapped_k = raw_opr(k_elem).fractional()
        exact_structure[mapped_k] = i
    return MomentumSpace(structure=restructure(exact_structure))


def _lazy_mapped_momentum_space(
    kspace: MomentumSpace,
    transform: np.ndarray,
    offset: np.ndarray,
    result_space: ReciprocalLattice,
    dim: int,
) -> MomentumSpace | None:
    """Permute a diagonal rational mesh without building one momentum per point."""
    periods = result_space.diagonal_periods
    if periods is None or len(periods) != dim:
        return None
    fractional = np.asarray(kspace.fractional_coords(), dtype=np.float64)
    wrapped = fractional @ transform.T + offset
    wrapped = wrapped - np.floor(wrapped)
    denoms = np.asarray(periods, dtype=np.float64)
    scaled = wrapped * denoms
    nearest = np.rint(scaled)
    if not np.allclose(scaled, nearest, rtol=0.0, atol=1e-6):
        return None
    numerators = np.mod(nearest.astype(np.int64), np.asarray(periods, dtype=np.int64))
    numerators = np.ascontiguousarray(numerators, dtype=np.int32)
    keys = _void_keys(numerators.astype(np.int64, copy=False))
    numerators = numerators[np.sort(_first_indices(keys))]
    return MomentumSpace.from_rational_grid(result_space, numerators, periods)


def _validate_block_transformable_tensor(
    tensor: Tensor, func_name: str, side: Literal["left", "right"]
) -> tuple[MomentumSpace, HilbertSpace]:
    if tensor.rank() != 3:
        raise ValueError(f"{func_name} requires a rank-3 tensor.")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}.")
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError(
            f"{func_name} requires the first dimension to be a MomentumSpace."
        )
    if not isinstance(tensor.dims[1], HilbertSpace):
        raise TypeError(
            f"{func_name} requires the second dimension to be a HilbertSpace."
        )
    if not isinstance(tensor.dims[2], HilbertSpace):
        raise TypeError(
            f"{func_name} requires the third dimension to be a HilbertSpace."
        )

    sampled_space = (
        cast(HilbertSpace, tensor.dims[1])
        if side == "left"
        else cast(HilbertSpace, tensor.dims[2])
    )
    return cast(MomentumSpace, tensor.dims[0]), sampled_space


def _pair_space_for_band_transform(
    mapped_kspace: MomentumSpace, kspace: MomentumSpace
) -> MomentumBlockSpace:
    count = min(mapped_kspace.dim, kspace.dim)
    index = np.arange(count, dtype=np.int32)
    return MomentumBlockSpace.from_indexed_pairs(mapped_kspace, kspace, index, index)


def _get_band_transform_from_spaces(
    t: Opr,
    kspace: MomentumSpace,
    target_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> MomentumBlockTensor:
    mapped_kspace = _momentum_map(kspace, lambda k: cast(Momentum, t @ k))
    if mapped_kspace.dim != kspace.dim:
        raise ValueError(
            "get_band_transform requires a one-to-one momentum map with no sector collisions."
        )

    if isinstance(t, PointGroupOpr):
        blocks = _point_group_band_blocks(
            t, kspace, mapped_kspace, target_space, device=device
        )
        return MomentumBlockTensor(
            data=blocks.data,
            dims=(
                _pair_space_for_band_transform(mapped_kspace, kspace),
                target_space,
                target_space,
            ),
        )

    fractional = FuncOpr(Offset, Offset.fractional)
    raw_space = cast(HilbertSpace, t @ target_space)
    new_space = cast(HilbertSpace, fractional @ raw_space)
    if not target_space.same_rays(new_space):
        raise ValueError(
            f"Hilbert space {target_space} is not closed under the transform {t}!"
        )

    transformed_fourier = fourier_transform(
        mapped_kspace, new_space, raw_space, device=device
    ).replace_dim(2, target_space)
    home_transform = cast(
        Tensor, target_space.cross_gram(new_space, device=device)
    ).replace_dim(1, new_space)
    transform = cast(Tensor, home_transform @ transformed_fourier)

    return MomentumBlockTensor(
        data=transform.data,
        dims=(
            _pair_space_for_band_transform(mapped_kspace, kspace),
            target_space,
            target_space,
        ),
    )


@overload
def get_band_transform(
    t: Opr,
    tensor: Tensor,
    side: Literal["left", "right"] = "left",
) -> MomentumBlockTensor:
    """
    Build a band transform from a rank-3 momentum-resolved tensor.
    """
    ...


@overload
def get_band_transform(
    t: Opr,
    kspace: MomentumSpace,
    target_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> MomentumBlockTensor:
    """
    Build a band transform directly from explicit symbolic spaces.

    This overload accepts a
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] and the
    sampled [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace]
    directly, then dispatches to the main
    [`get_band_transform`][qten.bands.get_band_transform] implementation.
    """
    ...


@multimethod
def get_band_transform(
    t: Opr,
    tensor: Tensor,
    side: Literal["left", "right"] = "left",
) -> MomentumBlockTensor:
    r"""
    Construct a reusable one-sided geometric basis-change operator for a
    momentum-resolved band tensor.

    Supported forms
    ---------------
    [`get_band_transform(t, tensor, side=...)`][qten.bands.get_band_transform]
        Build the transform from a rank-3 band tensor with dims
        `(MomentumSpace, HilbertSpace, HilbertSpace)`, using `side` to choose
        which Hilbert-space leg is sampled.

    [`get_band_transform(t, kspace, target_space, device=...)`][qten.bands.get_band_transform]
        Build the same transform directly from an explicit
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] `kspace`
        and sampled [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace]
        `target_space`, without first packaging them into a rank-3 tensor.

    Use cases
    ---------
    This helper is useful when the geometric action should be materialized once
    and then reused across multiple band tensors, when only one matrix leg of a
    non-Hermitian or rectangular band object should be transformed, or when the
    transform itself should be inspected as a
    [`MomentumBlockTensor`][qten.MomentumBlockTensor] rather than applied
    immediately.

    For example, a caller may build the left and right transforms separately,
    cache them, and apply them to several tensors sharing the same symbolic
    momentum and Hilbert spaces.

    This function factors one side of the geometric basis change performed by
    [`bandtransform`][qten.bands.bandtransform] into an explicit
    [`MomentumBlockTensor`][qten.MomentumBlockTensor] \(T_g\). For a
    momentum-resolved operator \(H\), the one-sided transformed tensor is
    recovered by \(T_g H\) when `side="left"` and by
    \(H T_g^\dagger\) when `side="right"`. Applying both sides requires
    composing the two separately constructed transforms.

    The leading axis of \(T_g\) is a
    [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace]
    storing ordered pairs `(t @ k, k)`: each block describes the basis map from
    the source momentum sector `k` to the transformed sector `t @ k`.

    Behavior
    --------
    This function does not transform tensor data directly. Instead it builds a
    block operator whose momentum-pair axis records how source sectors feed
    transformed sectors. The Hilbert-space block at each such pair combines:

    1. the symbolic action of `t` on the sampled basis,
    2. fractional wrapping back to the home unit cell, and
    3. the Fourier phase needed to keep Bloch conventions consistent after the
       geometric relabeling.

    On a spinful Hilbert space a
    [`PointGroupOpr`][qten.pointgroups.elements.PointGroupOpr] cannot use a
    one-to-one basis map: \(SU(2)\) mixes spin. That branch uses
    [`hilbert_repr`][qten.pointgroups.ops.hilbert_repr] for \(D(g,\Gamma)\) and
    multiplies each source column by the wrap phase of that orbital's image,
    so \(D(g,\Gamma)\) agrees with `hilbert_repr` while \(k\neq\Gamma\) keeps
    the Bloch translation phase.

    The returned transform is therefore the reusable one-sided ingredient of
    [`bandtransform`][qten.bands.bandtransform], not merely a permutation of
    momentum labels.

    Basis sampling
    --------------
    The input tensor may have dims `(K, B_left, B_right)` with potentially
    different left and right Hilbert spaces. The `side` argument chooses which
    matrix leg supplies the canonical Hilbert space used to assemble \(T_g\).

    Parameters
    ----------
    t : Opr
        Operator acting consistently on both
        [`Momentum`][qten.geometries.spatials.Momentum] and the
        [`Offset`][qten.geometries.spatials.Offset]-carrying basis states inside
        the sampled Hilbert space.
    tensor : Tensor
        Rank-3 momentum-space tensor with dims
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.
    side : Literal["left", "right"], optional
        Which matrix leg to sample when constructing the transform basis.
        `side="left"` uses `tensor.dims[1]`; `side="right"` uses
        `tensor.dims[2]`. The default is `"left"`.

    Returns
    -------
    MomentumBlockTensor
        Block transform tensor with dims
        `(MomentumBlockSpace, B, B)`, where `B` is the sampled Hilbert space
        selected by `side`.

    Raises
    ------
    ValueError
        If `tensor` is not rank 3, if the transformed Hilbert space is not
        closed on the sampled basis after fractional wrapping, or if the
        momentum action of `t` is not one-to-one on the input
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace].
    TypeError
        If the tensor dims do not have the required
        `MomentumSpace/HilbertSpace/HilbertSpace` structure.

    Notes
    -----
    The generated API docs for this module show overload signatures, but the
    prose is rendered from this public implementation docstring. The explicit
    space overload accepts `kspace` and `target_space` directly, then
    dispatches here through the shared construction path.

    Examples
    --------
    Build and apply only the left transform:

    ```python
    T_left = get_band_transform(t, tensor, side="left")
    routed = T_left @ tensor
    ```

    Build both one-sided transforms explicitly and compose them:

    ```python
    T_left = get_band_transform(t, tensor, side="left")
    T_right = get_band_transform(t, tensor, side="right")
    transformed = T_left @ tensor @ T_right.h(-2, -1)
    ```

    Build the transform directly from symbolic spaces:

    ```python
    T_left = get_band_transform(t, kspace, hilbert_space, device=device)
    ```

    See Also
    --------
    [`bandtransform(t, tensor, opt=...)`][qten.bands.bandtransform]
        Public wrapper that applies one-sided or two-sided band transforms.
    [`get_band_fold(transform, tensor, side=...)`][qten.bands.get_band_fold]
        Folding analogue that builds the corresponding block transform for a
        basis-change-induced Brillouin-zone fold.
    """
    kspace, target_space = _validate_block_transformable_tensor(
        tensor, "get_band_transform", side
    )
    return _get_band_transform_from_spaces(
        t, kspace, target_space, device=tensor.device
    )


# mypy does not model multimethod's dynamic .register API.
@get_band_transform.register  # type: ignore[attr-defined]
def _(
    t: Opr,
    kspace: MomentumSpace,
    target_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> MomentumBlockTensor:
    return _get_band_transform_from_spaces(t, kspace, target_space, device=device)


def _get_band_fold_from_spaces(
    transform: BasisTransform,
    k_space: MomentumSpace,
    target_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> MomentumBlockTensor:
    reciprocal_lattice = _reciprocal_of_momentum_space(k_space)
    lattice = reciprocal_lattice.dual

    scaled_lattice = transform(lattice)
    scaled_reciprocal_lattice = scaled_lattice.dual
    transformed_unit_cell = tuple(
        sorted(scaled_lattice.unit_cell.values(), key=lambda x: tuple(x.rep))
    )
    enlarge_unit_cell = tuple(r.rebase(lattice) for r in transformed_unit_cell)

    rebased_hilbert = HilbertSpace.new(
        psi.replace(r)
        for r in enlarge_unit_cell
        for psi in _basis_states_at_fractional_offset(target_space, r)
    )
    transformed_hilbert = HilbertSpace.new(
        psi.replace(r_out)
        for r, r_out in zip(enlarge_unit_cell, transformed_unit_cell)
        for psi in _basis_states_at_fractional_offset(target_space, r)
    )

    f = fourier_transform(k_space, target_space, rebased_hilbert, device=device)
    vratio = np.sqrt(len(enlarge_unit_cell) / len(lattice.unit_cell))
    fh = (f / vratio).h(-2, -1)

    new_k_space = brillouin_zone(scaled_reciprocal_lattice)
    precision = get_precision_config()
    old_basis_np = np.array(reciprocal_lattice.basis.evalf(), dtype=precision.np_float)
    new_basis_np = np.array(
        scaled_reciprocal_lattice.basis.evalf(), dtype=precision.np_float
    )
    M_rebase = np.linalg.solve(new_basis_np, old_basis_np)
    k_indices = _momentum_match_indices(k_space, new_k_space, M_rebase, device=device)
    dst_idx = np.ascontiguousarray(
        k_indices.data.detach().cpu().numpy(), dtype=np.int32
    )
    src_idx = np.arange(k_space.dim, dtype=np.int32)
    pair_space = MomentumBlockSpace.from_indexed_pairs(
        new_k_space, k_space, dst_idx, src_idx
    )

    return MomentumBlockTensor(
        data=fh.data,
        dims=(pair_space, transformed_hilbert, target_space),
    )


@overload
def get_band_fold(
    transform: BasisTransform,
    tensor: Tensor,
    side: Literal["left", "right"] = "left",
) -> MomentumBlockTensor:
    """
    Build a band-folding transform from a rank-3 momentum-resolved tensor.
    """
    ...


@overload
def get_band_fold(
    transform: BasisTransform,
    k_space: MomentumSpace,
    target_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> MomentumBlockTensor:
    """
    Build a band-folding transform directly from explicit symbolic spaces.

    This overload accepts a
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] and the
    sampled [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace]
    directly, then dispatches to the main
    [`get_band_fold`][qten.bands.get_band_fold] implementation.
    """
    ...


@multimethod
def get_band_fold(
    transform: BasisTransform,
    tensor: Tensor,
    side: Literal["left", "right"] = "left",
) -> MomentumBlockTensor:
    r"""
    Construct a reusable one-sided Brillouin-zone folding operator for a
    momentum-resolved band tensor.

    Supported forms
    ---------------
    [`get_band_fold(transform, tensor, side=...)`][qten.bands.get_band_fold]
        Build the folding transform from a rank-3 band tensor with dims
        `(MomentumSpace, HilbertSpace, HilbertSpace)`, using `side` to choose
        which Hilbert-space leg is sampled.

    [`get_band_fold(transform, k_space, target_space, device=...)`][qten.bands.get_band_fold]
        Build the same folding transform directly from an explicit
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] `k_space`
        and sampled [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace]
        `target_space`, without first packaging them into a rank-3 tensor.

    Use cases
    ---------
    This helper is useful when Brillouin-zone folding should be factored into a
    reusable one-sided operator, when left and right Hilbert-space legs should
    be folded independently, or when the folding map itself should be examined
    as a block tensor before applying it to data.

    Typical workflows include caching folded-cell transforms for repeated use,
    applying folding to only one matrix leg of a tensor, or explicitly
    constructing the left and right folded operators before composing them.

    This function factors one side of the Brillouin-zone folding operation
    into an explicit [`MomentumBlockTensor`][qten.MomentumBlockTensor] \(T_g\).
    For a momentum-resolved operator \(H\), the one-sided folded tensor is
    recovered by \(T_g H\) when `side="left"` and by
    \(H T_g^\dagger\) when `side="right"`. Folding both sides requires
    composing the two separately constructed transforms.

    Each block of \(T_g\) is labelled by a pair
    \((k_{\mathrm{fold}}, k)\) on its leading
    [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace],
    where \(k\) is a momentum of the original Brillouin zone and
    \(k_{\mathrm{fold}}\) is the momentum sector it maps to in the folded
    zone.
    The Hilbert-space legs encode the Fourier-based change of basis between the
    original unit cell and the enlarged transformed cell.

    Behavior
    --------
    Folding changes both the momentum grid and the real-space basis. This
    helper builds the one-sided block operator that performs those two tasks
    together:

    1. each source momentum sector is routed to its folded-zone momentum,
    2. the sampled Hilbert-space basis is enlarged to the transformed unit
       cell, and
    3. the corresponding Fourier change of basis is assembled into each block.

    The result is not just a relabeling of momentum sectors. It is the
    reusable one-sided ingredient of [`bandfold`][qten.bands.bandfold] that
    carries both sector routing and enlarged-cell basis conversion.
    When multiple basis states share the same fractional site within the
    sampled Hilbert space, all of them are preserved in the enlarged folded
    basis.

    Basis sampling
    --------------
    The input tensor may have dims `(K, B_left, B_right)` with potentially
    different left and right Hilbert spaces. The `side` argument chooses which
    leg supplies the canonical basis from which the folding transform is built.

    Parameters
    ----------
    transform : BasisTransform
        Direct-lattice basis transformation that defines the folded Brillouin
        zone.
    tensor : Tensor
        Rank-3 momentum-space tensor with dims
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.
    side : Literal["left", "right"], optional
        Which matrix leg to sample when constructing the folding basis.
        `side="left"` uses `tensor.dims[1]`; `side="right"` uses
        `tensor.dims[2]`. The default is `"left"`.

    Returns
    -------
    MomentumBlockTensor
        Block folding tensor with dims `(MomentumBlockSpace, B_fold, B)`, where
        `B` is the sampled input Hilbert space selected by `side` and
        `B_fold` is the corresponding enlarged folded-cell Hilbert space.

    Raises
    ------
    ValueError
        If `tensor` is not rank 3, if its momentum axis is empty or
        inconsistent, or if the sampled Hilbert basis has no states at a
        required unit-cell offset during the folding construction.
    TypeError
        If the tensor dims do not have the required
        `MomentumSpace/HilbertSpace/HilbertSpace` structure, or if the momentum
        axis is not backed by a
        [`ReciprocalLattice`][qten.geometries.spatials.ReciprocalLattice].

    Notes
    -----
    The generated API docs for this module show overload signatures, but the
    prose is rendered from this public implementation docstring. The explicit
    space overload accepts `k_space` and `target_space` directly, then
    dispatches here through the shared folding construction path.

    Examples
    --------
    Build and apply only the right folding transform:

    ```python
    T_right = get_band_fold(transform, tensor, side="right")
    routed = tensor @ T_right.h(-2, -1)
    ```

    Build both one-sided folding transforms explicitly:

    ```python
    T_left = get_band_fold(transform, tensor, side="left")
    T_right = get_band_fold(transform, tensor, side="right")
    folded = T_left @ tensor @ T_right.h(-2, -1)
    ```

    Build the folding transform directly from symbolic spaces:

    ```python
    T_left = get_band_fold(transform, k_space, hilbert_space, device=device)
    ```

    See Also
    --------
    [`bandfold(transform, tensor, opt=...)`][qten.bands.bandfold]
        Public wrapper that applies this block folding transform to a band
        tensor.
    [`get_band_transform(t, tensor, side=...)`][qten.bands.get_band_transform]
        Symmetry-transform analogue that constructs a momentum-block transform
        without Brillouin-zone folding.
    """
    k_space, target_space = _validate_block_transformable_tensor(
        tensor, "get_band_fold", side
    )
    return _get_band_fold_from_spaces(
        transform, k_space, target_space, device=tensor.device
    )


# mypy does not model multimethod's dynamic .register API.
@get_band_fold.register  # type: ignore[attr-defined]
def _(
    transform: BasisTransform,
    k_space: MomentumSpace,
    target_space: HilbertSpace,
    *,
    device: Optional[Device] = None,
) -> MomentumBlockTensor:
    return _get_band_fold_from_spaces(transform, k_space, target_space, device=device)


def bandtransform(
    t: Opr,
    tensor: Tensor,
    opt: Literal["left", "right", "both"] = "both",
) -> Tensor:
    r"""
    Apply a basis transform to a momentum-resolved operator tensor.

    The expected tensor shape is `(K, B_left, B_right)` where `K` is a
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] and
    `B_left`, `B_right` are
    [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] axes. This
    function applies the operator-induced basis transform on the selected
    Hilbert-space legs of the band tensor.

    For each transformed side, a k-dependent matrix is built from the action of
    `t` on the Hilbert-space basis and Fourier transforms that connect Bloch and
    real-space sectors.

    Mathematical action
    -------------------
    Let \(B_{\mathrm{left}}\) and \(B_{\mathrm{right}}\) be the input
    Hilbert-space bases and let the corresponding transformed bases be
    \(tB_{\mathrm{left}}\) and \(tB_{\mathrm{right}}\). After wrapping
    transformed sites back to the home unit cell, the finite Fourier transform
    contributes a momentum-dependent phase. The resulting basis-change matrices
    are denoted \(U_t^{(\mathrm{left})}(k)\) and
    \(U_t^{(\mathrm{right})}(k)\). When routed contributions are collapsed back
    onto the transformed momentum grid, the transformed band block is one of:

    `opt="left"`:
    \(H'(t k) = U_t^{(\mathrm{left})}(k)\,H(k)\)

    `opt="right"`:
    \(H'(t k) = H(k)\,U_t^{(\mathrm{right})}(k)^\dagger\)

    `opt="both"`:
    \(H'(t k) = U_t^{(\mathrm{left})}(k)\,H(k)\,U_t^{(\mathrm{right})}(k)^\dagger\)

    Momentum handling
    -----------------
    The action on [`Momentum`][qten.geometries.spatials.Momentum] is treated as
    a relabeling or permutation of sectors. For `opt="both"`, the output
    tensor carries the transformed momentum axis
    `mapped_kspace = {t @ k | k in kspace}`. For `opt="left"` and
    `opt="right"`, the implementation instead preserves a routed
    [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace] pair
    axis so each source block remains attached to its transformed target
    sector. In either case, the selected Hilbert-space transforms are applied
    before any optional collapse back to a plain
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace].

    Notes
    -----
    This function accepts a general [`Opr`][qten.symbolics.hilbert_space.Opr], but not every [`Opr`][qten.symbolics.hilbert_space.Opr] is valid here.
    In practice, `t` must act coherently across the real-space and
    momentum-space labels carried by the tensor:

    `t @ k` must be defined for each
    [`Momentum`][qten.geometries.spatials.Momentum] in the first tensor axis.
    `t @ psi` must be defined for each
    [`U1Basis`][qten.symbolics.hilbert_space.U1Basis] in the Hilbert-space
    axes, in particular for the
    [`Offset`][qten.geometries.spatials.Offset] irrep stored inside each basis
    state.
    The Hilbert-space action and momentum action must be dual-compatible, so
    that the Fourier transform remains consistent after applying `t`.
    For each selected side, after applying
    [`FuncOpr(Offset, Offset.fractional)`][qten.symbolics.hilbert_space.FuncOpr],
    the transformed Hilbert space must have the same rays as the sampled input
    basis on that side. Otherwise the transformed basis does not close on that
    band leg and this function raises `ValueError`.

    Operators that only act on abstract [`U1Basis`][qten.symbolics.hilbert_space.U1Basis] values or only on [`Momentum`][qten.geometries.spatials.Momentum]
    values are not sufficient. The operator must provide matching actions on
    site offsets and crystal momentum.

    Parameters
    ----------
    t : Opr
        Operator to apply. It must satisfy the compatibility conditions
        described in the notes below.
    tensor : Tensor
        Momentum-space tensor with dims
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.
    opt : Literal["left", "right", "both"], optional
        Which matrix legs to transform. `"left"` applies only the left
        transform, `"right"` applies only the right transform, and `"both"`
        applies independent transforms on both sides. The default is `"both"`.

    Returns
    -------
    Tensor
        If `opt="both"`, returns the transformed tensor with a transformed
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] axis and
        transformed Hilbert-space matrix legs.
        If `opt="left"` or `opt="right"`, returns the corresponding one-sided
        routed intermediate as a
        [`MomentumBlockTensor`][qten.MomentumBlockTensor] whose leading
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace]
        axis stores ordered pairs `(t @ k, k)` or `(k, t @ k)`,
        respectively. In those one-sided modes, the transformed momentum labels
        are carried on the pair axis rather than collapsed back to a plain
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace].

    Raises
    ------
    ValueError
        If `tensor` is not rank 3 with a
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] axis and
        two [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] axes.
        Also raised if a selected transformed Hilbert-space side is not closed
        under the action of `t`, or if the momentum action of `t` is not
        one-to-one on the input momentum space.
    TypeError
        If the tensor dims do not have the required
        `MomentumSpace/HilbertSpace/HilbertSpace` structure.
    """
    if opt not in ("left", "right", "both"):
        raise ValueError(f"opt must be 'left', 'right', or 'both', got {opt!r}.")
    if opt == "left":
        return cast(Tensor, get_band_transform(t, tensor, side="left") @ tensor)
    if opt == "right":
        right_transform = get_band_transform(t, tensor, side="right")
        return cast(Tensor, tensor @ right_transform.h(-2, -1))

    left_transform = get_band_transform(t, tensor, side="left")
    right_transform = get_band_transform(t, tensor, side="right")
    return cast(Tensor, left_transform @ tensor @ right_transform.h(-2, -1))


def bandfold(
    transform: BasisTransform,
    tensor: Tensor,
    opt: Literal["left", "right", "both"] = "both",
) -> Tensor:
    r"""
    Fold a momentum-resolved band tensor into the Brillouin zone of a
    transformed lattice basis.

    The input tensor is expected to have dimensions
    `(MomentumSpace, HilbertSpace, HilbertSpace)`. The basis transformation is
    applied to the direct lattice underlying the
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] axis, which
    produces a new Brillouin zone and a corresponding momentum remapping. One
    or both [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] legs
    are enlarged to match the transformed unit cell, Fourier-space changes of
    basis are applied, and the momentum sectors are then gathered into the new
    momentum grid. If multiple basis states share the same site offset in the
    sampled Hilbert space, folding preserves all of them at the corresponding
    folded-cell site.

    Mathematical action
    -------------------
    A forward basis transform coarsens the direct lattice basis, so the
    reciprocal Brillouin zone shrinks and multiple old momenta fold onto one
    new momentum sector. If \(F_{\mathrm{left}}(k)\) and
    \(F_{\mathrm{right}}(k)\) are the Fourier-based change-of-basis maps on the
    selected tensor legs, then, after routed contributions are collapsed onto
    the folded momentum grid, the folded block is one of:

    `opt="left"`:
    \(H_{\mathrm{fold}}(k') \mathrel{+}= F_{\mathrm{left}}(k)^\dagger H(k)\)

    `opt="right"`:
    \(H_{\mathrm{fold}}(k') \mathrel{+}= H(k) F_{\mathrm{right}}(k)\)

    `opt="both"`:
    \(H_{\mathrm{fold}}(k') \mathrel{+}= F_{\mathrm{left}}(k)^\dagger H(k) F_{\mathrm{right}}(k)\)

    with \(k' = \mathrm{fold}(k)\).

    Parameters
    ----------
    transform : BasisTransform
        Basis change applied to the direct lattice associated with the momentum
        axis.
    tensor : Tensor
        Rank-3 tensor with dimensions
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.
    opt : Literal["left", "right", "both"], optional
        Which matrix legs to fold. `"left"` folds only the left leg,
        `"right"` folds only the right leg, and `"both"` folds both legs. The
        default is `"both"`.

    Returns
    -------
    Tensor
        If `opt="both"`, returns the folded tensor on the transformed
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] grid with
        both Hilbert-space legs expressed in the folded-cell basis.
        If `opt="left"` or `opt="right"`, returns the corresponding one-sided
        routed intermediate as a
        [`MomentumBlockTensor`][qten.MomentumBlockTensor] whose leading
        [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace]
        axis stores ordered pairs `(k_fold, k)` or `(k, k_fold)`,
        respectively. In those one-sided modes, accumulation onto the folded
        momentum grid is deferred until the complementary side is composed.

    Raises
    ------
    ValueError
        If the tensor is not rank-3, if the momentum space is empty, or if the
        momentum axis does not belong to a single Brillouin zone. Also raised
        if the sampled Hilbert basis on a selected side has no states at a
        required unit-cell offset during the folding construction.
    TypeError
        If the momentum axis is not a
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace], if its
        underlying space is not a
        [`ReciprocalLattice`][qten.geometries.spatials.ReciprocalLattice], or
        if the selected Hilbert-space leg is not a
        [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace].
    """
    if opt not in ("left", "right", "both"):
        raise ValueError(f"opt must be 'left', 'right', or 'both', got {opt!r}.")
    if opt == "left":
        return cast(Tensor, get_band_fold(transform, tensor, side="left") @ tensor)
    if opt == "right":
        right_fold = get_band_fold(transform, tensor, side="right")
        return cast(Tensor, tensor @ right_fold.h(-2, -1))

    left_fold = get_band_fold(transform, tensor, side="left")
    if tensor.dims[1] == tensor.dims[2]:
        right_fold = left_fold
    else:
        right_fold = get_band_fold(transform, tensor, side="right")
    return cast(Tensor, left_fold @ tensor @ right_fold.h(-2, -1))


def bandunfold(
    inverse_transform: InverseBasisTransform,
    tensor: Tensor,
) -> Tensor:
    r"""
    Unfold a folded momentum-resolved band tensor using an inverse basis transform.

    The input is expected to have dimensions `(MomentumSpace, HilbertSpace,
    HilbertSpace)` where the
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] axis lives on a
    transformed (folded) Brillouin zone. The inverse transform maps that folded
    lattice back to the primitive one and recovers dimensions
    `(K_primitive, B_primitive, B_primitive)`.

    Mathematical action
    -------------------
    Unfolding routes each primitive momentum \(k\) to its parent folded
    momentum \(\bar{k}\), gathers \(H_{\mathrm{fold}}(\bar{k})\), and then
    projects it back to the primitive-cell basis with a Fourier map \(F(k)\):
    \(H_{\mathrm{unfold}}(k)
    = F(k)\,H_{\mathrm{fold}}(\bar{k})\,F(k)^\dagger\). In code, the parent-sector lookup is `tensor.data[k_indices.data]`, and the
    final basis projection is `f @ gathered @ f.h(-2, -1)`.

    Parameters
    ----------
    inverse_transform : InverseBasisTransform
        Inverse basis transform that maps the folded direct lattice back to the
        primitive lattice.
    tensor : Tensor
        Rank-3 folded band tensor with dimensions
        `(MomentumSpace, HilbertSpace, HilbertSpace)`.

    Returns
    -------
    Tensor
        Unfolded tensor on the primitive Brillouin-zone
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] grid with
        primitive [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace]
        matrix axes.

    Raises
    ------
    TypeError
        If `inverse_transform` is not an
        [`InverseBasisTransform`][qten.geometries.basis_transform.InverseBasisTransform],
        if the tensor axes do not have the required symbolic space types, or if
        the momentum axis is not backed by a
        [`ReciprocalLattice`][qten.geometries.spatials.ReciprocalLattice].
    ValueError
        If `tensor` is not rank 3, if the momentum space is empty, or if the
        momentum axis mixes incompatible reciprocal lattices.
    """
    if not isinstance(inverse_transform, InverseBasisTransform):
        raise TypeError(
            "bandunfold requires InverseBasisTransform, "
            f"but got {type(inverse_transform)}"
        )
    if tensor.rank() != 3:
        raise ValueError(
            f"Input tensor must be of rank 3, but has rank {tensor.rank()}"
        )
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError(
            "The first dimension of the tensor must be a MomentumSpace, "
            f"but is of type {type(tensor.dims[0])}"
        )
    if not isinstance(tensor.dims[1], HilbertSpace):
        raise TypeError(
            "The second dimension of the tensor must be a HilbertSpace, "
            f"but is of type {type(tensor.dims[1])}"
        )
    if not isinstance(tensor.dims[2], HilbertSpace):
        raise TypeError(
            "The third dimension of the tensor must be a HilbertSpace, "
            f"but is of type {type(tensor.dims[2])}"
        )

    k_space = cast(MomentumSpace, tensor.dims[0])
    folded_reciprocal_lattice = _reciprocal_of_momentum_space(k_space)
    folded_lattice = folded_reciprocal_lattice.dual

    primitive_lattice = cast(Lattice, inverse_transform(folded_lattice))

    row_hilbert = cast(HilbertSpace, tensor.dims[1])
    col_hilbert = cast(HilbertSpace, tensor.dims[2])
    if row_hilbert != col_hilbert:
        if row_hilbert.same_rays(col_hilbert):
            tensor = tensor.align(1, col_hilbert)
        else:
            raise ValueError(
                "bandunfold requires dims[1] and dims[2] to represent the same "
                f"folded Hilbert space rays, got {row_hilbert!r} and {col_hilbert!r}."
            )

    folded_hilbert = col_hilbert

    primitive_reciprocal_lattice = primitive_lattice.dual
    primitive_k_space = brillouin_zone(primitive_reciprocal_lattice)

    rebased_states = []
    for psi in folded_hilbert:
        u1_psi = cast(U1Basis, psi)
        rebased_states.append(
            u1_psi.replace(u1_psi.irrep_of(Offset).rebase(primitive_lattice))
        )
    rebased_hilbert = HilbertSpace.new(rebased_states)

    primitive_states: "OrderedDict[U1Basis, int]" = OrderedDict()
    for psi in rebased_states:
        primitive_state = psi.replace(psi.irrep_of(Offset).fractional())
        if primitive_state not in primitive_states:
            primitive_states[primitive_state] = len(primitive_states)
    primitive_hilbert = HilbertSpace(structure=primitive_states)

    # Route each primitive-k sector to its folded-k parent.
    precision = get_precision_config()
    primitive_basis_np = np.array(
        primitive_reciprocal_lattice.basis.evalf(), dtype=precision.np_float
    )
    folded_basis_np = np.array(
        folded_reciprocal_lattice.basis.evalf(), dtype=precision.np_float
    )
    M_rebase = np.linalg.solve(folded_basis_np, primitive_basis_np)
    k_indices = _momentum_match_indices(
        primitive_k_space, k_space, M_rebase, device=tensor.device
    )

    gathered = Tensor(
        data=tensor.data[k_indices.data],
        dims=(primitive_k_space, tensor.dims[1], tensor.dims[2]),
    )
    for dim in (1, 2):
        if gathered.dims[dim] == folded_hilbert:
            gathered = gathered.replace_dim(dim, rebased_hilbert)

    f = fourier_transform(
        primitive_k_space, primitive_hilbert, rebased_hilbert, device=tensor.device
    )
    vratio = np.sqrt(rebased_hilbert.dim / primitive_hilbert.dim)
    f = f / vratio
    unfolded = f @ gathered @ f.h(-2, -1)
    return unfolded


def cartesian_scale(tensor: Tensor, scale: Sequence[sy.Expr | int]) -> Tensor:
    r"""
    Rescale the Cartesian geometry of a momentum-resolved tensor in place of
    selecting or interpolating its information.

    For Cartesian scale matrix \(S=\operatorname{diag}(s_1,\ldots,s_d)\), a
    direct-lattice basis \(A\) becomes \(SA\). Its reciprocal basis therefore
    becomes \(S^{-T}G\). Fractional real-space and momentum coordinates,
    periodic boundaries, unit-cell sites, tensor data, and every axis size are
    preserved.

    Parameters
    ----------
    tensor : Tensor
        Momentum-resolved tensor whose first axis is a
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace].
    scale : Sequence[sympy.Expr | int]
        Nonzero Cartesian scale factor for each spatial direction. Entries
        must be Python integers or symbolic SymPy expressions.

    Returns
    -------
    Tensor
        A tensor sharing the original data with geometrically rescaled
        `MomentumSpace` and spatial `HilbertSpace` dimensions.

    Raises
    ------
    ValueError
        If a scale entry is zero or its length differs from the spatial
        dimension.
    TypeError
        If the first tensor dimension is not a `MomentumSpace`, a momentum is
        not backed by a `ReciprocalLattice`, or a scale entry is neither an
        integer nor a SymPy expression.
    """
    if tensor.rank() < 1:
        raise ValueError("cartesian_scale requires a tensor with at least one axis.")
    if not isinstance(tensor.dims[0], MomentumSpace):
        raise TypeError(
            "The first dimension of the tensor must be a MomentumSpace, "
            f"but is of type {type(tensor.dims[0])}"
        )

    if any(
        not isinstance(entry, sy.Expr)
        and (not isinstance(entry, int) or isinstance(entry, bool))
        for entry in scale
    ):
        raise TypeError("cartesian_scale scale entries must be int or sympy.Expr.")
    factors = tuple(sy.sympify(entry) for entry in scale)
    if any(sy.simplify(entry) == 0 for entry in factors):
        raise ValueError("cartesian_scale scale entries must all be nonzero.")

    scaled_spaces: dict[AffineSpace, AffineSpace] = {}

    def scale_space(space: AffineSpace) -> AffineSpace:
        if len(factors) != space.dim:
            raise ValueError(
                "cartesian_scale scale must have one entry per Cartesian direction: "
                f"expected {space.dim}, got {len(factors)}."
            )
        if space not in scaled_spaces:
            basis = ImmutableDenseMatrix.diag(*factors) @ space.basis
            scaled_spaces[space] = (
                Lattice(
                    basis=basis,
                    boundaries=space.boundaries,
                    unit_cell={
                        name: site.rep for name, site in space.unit_cell.items()
                    },
                )
                if isinstance(space, Lattice)
                else AffineSpace(basis=basis)
            )
        return scaled_spaces[space]

    def scale_momentum(momentum: Momentum) -> Momentum:
        if not isinstance(momentum.space, ReciprocalLattice):
            raise TypeError(
                "Momentum must be backed by a ReciprocalLattice, got "
                f"{type(momentum.space).__name__}."
            )
        return Momentum(
            rep=momentum.rep,
            space=cast(Lattice, scale_space(momentum.space.dual)).dual,
        )

    def scale_hilbert(space: HilbertSpace) -> HilbertSpace:
        states: list[U1Basis] = []
        for state in space.elements():
            base = tuple(
                Offset(rep=irrep.rep, space=scale_space(irrep.space))
                if isinstance(irrep, Offset)
                else irrep
                for irrep in state.base
            )
            states.append(U1Basis(coef=state.coef, base=base))
        return HilbertSpace.new(states)

    dims = tuple(
        dim.map(scale_momentum)
        if isinstance(dim, MomentumSpace)
        else scale_hilbert(dim)
        if isinstance(dim, HilbertSpace)
        else dim
        for dim in tensor.dims
    )
    return Tensor(data=tensor.data, dims=dims)
