r"""
Momentum-block tensor types and specialized multiplication rules.

This module defines a rank-3 [`Tensor`][qten.linalg.tensors.Tensor] subtype for
momentum-resolved block matrices whose first axis stores ordered momentum pairs
`(k1, k2)`. Each entry on that leading axis labels one matrix block acting
between two symbolic state-space sectors, so a
[`MomentumBlockTensor`][qten.MomentumBlockTensor]
has dims `(MomentumBlockSpace, StateSpace, StateSpace)`.

Mathematical convention
-----------------------
Write the leading momentum-pair space as
\(K_{\mathrm{block}} = \{(k_1, k_2)\}\). A momentum block tensor represents a
family of matrices
\(A_{(k_1, k_2)}\), stored as a rank-3 tensor with

Axis `0`: momentum-pair labels `(k1, k2)`.
Axis `1`: left symbolic basis labels.
Axis `2`: right symbolic basis labels.

The specialized `@` rules in this module interpret the pair axis as block
metadata rather than as a generic batch axis:

`MomentumBlockTensor @ Tensor`: uses the second momentum `k2` to select the
right-hand momentum block before multiplying.
`Tensor @ MomentumBlockTensor`: uses the first momentum `k1` to select the
left-hand momentum block.
`MomentumBlockTensor @ MomentumBlockTensor`: composes compatible block pairs
`(k1, k2)` and `(k2, k3)` into `(k1, k3)` and accumulates duplicates.

Repository usage
----------------
This type sits between the generic symbolic tensor layer in
[`qten.linalg.tensors`][qten.linalg.tensors] and momentum-resolved operator
logic. It is intentionally more structured than a plain
[`Tensor`][qten.linalg.tensors.Tensor]: the rank is fixed to `3`, the first dim
must be a [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace],
and the last two dims must be
[`StateSpace`][qten.symbolics.state_space.StateSpace] axes.

Axis-order restrictions
-----------------------
Because axis `0` is not an ordinary batch axis but a
[`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace] carrying
ordered pairs `(k1, k2)`, only matrix-leg swaps are meaningfully supported.

Supported: `transpose(1, 2)` and `permute(0, 2, 1)`. They swap the matrix
legs and simultaneously transpose the momentum-pair labels
`(k1, k2) -> (k2, k1)`.
Supported: `h(1, 2)` and the common shorthand `h(-2, -1)`. They conjugate the
matrix data and then swap the last two axes.
Unsupported: any transpose or permutation involving axis `0`, such as
`transpose(0, 1)`, `transpose(0, 2)`, `permute(1, 0, 2)`, or
`permute(2, 1, 0)`. These operations move the momentum-block axis out of
position `0`, break the structural invariant of the type, and are expected to
fail validation.
"""

from dataclasses import dataclass
from dataclasses import replace
from collections import OrderedDict
from typing import Any, Tuple, cast

import numpy as np
import torch

from .tensors import Tensor, permute, strict_dims, transpose
from ..abstracts import Operable
from ..geometries import Momentum
from ..symbolics import MomentumSpace, MomentumBlockSpace, StateSpace
from ..symbolics.state_space import (
    _reduced_momentum_pq,
    _void_keys,
    embedding_order,
    lazy_momentum_block,
)
from ..validations import need_validation


_PAIR_PRODUCT_CHUNK_BYTES = 256 * 1024 * 1024


def _pair_product_chunk(
    n_pairs: int, left_dim: int, right_dim: int, dtype: torch.dtype
) -> int:
    """How many pair products fit in the temporary budget.

    A product no larger than one chunk is evaluated in a single matmul.
    """
    element = torch.empty((), dtype=dtype).element_size()
    bytes_per_mat = left_dim * right_dim * element
    budget = max(1, _PAIR_PRODUCT_CHUNK_BYTES // max(bytes_per_mat, 1))
    if n_pairs <= budget:
        return n_pairs
    return budget


def _accumulate_pair_products(
    left_rows: torch.Tensor,
    right_rows: torch.Tensor,
    left_index: torch.Tensor,
    right_index: torch.Tensor,
    out_index: torch.Tensor,
    n_out: int,
    left_dim: int,
    right_dim: int,
) -> torch.Tensor:
    """Sum ``left[i] @ right[i]`` into ``out_index`` without one giant product tensor."""
    n_pairs = int(left_index.shape[0])
    dtype = torch.promote_types(left_rows.dtype, right_rows.dtype)
    chunk = _pair_product_chunk(n_pairs, left_dim, right_dim, dtype)
    if n_pairs <= chunk:
        left_data = left_rows.index_select(0, left_index)
        right_data = right_rows.index_select(0, right_index)
        left_data, right_data = _promote_matmul_operands(left_data, right_data)
        contributions = torch.matmul(left_data, right_data)
        data = contributions.new_zeros((n_out, left_dim, right_dim))
        data.index_add_(0, out_index, contributions)
        return data
    data = torch.zeros(
        (n_out, left_dim, right_dim),
        dtype=dtype,
        device=left_rows.device,
    )
    for start in range(0, n_pairs, chunk):
        stop = min(start + chunk, n_pairs)
        left_data = left_rows.index_select(0, left_index[start:stop])
        right_data = right_rows.index_select(0, right_index[start:stop])
        left_data, right_data = _promote_matmul_operands(left_data, right_data)
        contrib = torch.matmul(left_data, right_data)
        if data.dtype != contrib.dtype or data.device != contrib.device:
            data = data.to(device=contrib.device, dtype=contrib.dtype)
        slot = out_index[start:stop]
        if slot.device != data.device:
            slot = slot.to(data.device)
        data.index_add_(0, slot, contrib)
    return data


def _promote_matmul_operands(
    left: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast two tensors to a shared dtype suitable for `torch.matmul`."""
    common_dtype = torch.promote_types(left.dtype, right.dtype)
    if left.dtype != common_dtype:
        left = left.to(common_dtype)
    if right.dtype != common_dtype:
        right = right.to(common_dtype)
    return left, right


def _contract_gather_indices(
    contract_space: MomentumBlockSpace,
    momentum_space: MomentumSpace,
    component: int,
    *,
    device: torch.device,
) -> torch.LongTensor:
    """
    Build gather indices from one component of a momentum-pair axis.

    Parameters
    ----------
    contract_space : MomentumBlockSpace
        Pair-labelled axis whose entries are queried component-wise.
    momentum_space : MomentumSpace
        Single-momentum axis providing the destination index mapping.
    component : int
        Pair component to extract: `0` for `k1`, `1` for `k2`.
    device : torch.device
        Torch device on which the index tensor should be allocated.

    Returns
    -------
    torch.LongTensor
        One index per entry of `contract_space`, ordered like that space.

    Raises
    ------
    ValueError
        If any requested momentum is missing from `momentum_space`.
    """
    block = lazy_momentum_block(contract_space)
    if block is not None:
        if component == 0:
            src_space, idx = block.left_space, block.left_idx
        elif component == 1:
            src_space, idx = block.right_space, block.right_idx
        else:
            raise ValueError(f"component must be 0 or 1, got {component}.")
        if src_space is momentum_space or src_space == momentum_space:
            return cast(
                torch.LongTensor,
                torch.as_tensor(
                    np.array(idx, dtype=np.int64, copy=True),
                    dtype=torch.long,
                    device=device,
                ),
            )
        idx_i64 = np.asarray(idx, dtype=np.int64)
        if idx_i64.size == 0:
            return cast(
                torch.LongTensor,
                torch.empty((0,), dtype=torch.long, device=device),
            )
        unique_src_idx, inverse = np.unique(idx_i64, return_inverse=True)
        used_space = cast(MomentumSpace, src_space[unique_src_idx])
        try:
            order = embedding_order(used_space, momentum_space)
        except ValueError as exc:
            raise ValueError(
                "The momentum-resolved operand is missing a momentum required by the contract space."
            ) from exc
        mapped = np.asarray(order, dtype=np.int64)[inverse]
        return cast(
            torch.LongTensor,
            torch.as_tensor(mapped, dtype=torch.long, device=device),
        )
    try:
        return cast(
            torch.LongTensor,
            torch.tensor(
                [
                    momentum_space.structure[pair[component]]
                    for pair in contract_space.structure.keys()
                ],
                dtype=torch.long,
                device=device,
            ),
        )
    except KeyError as exc:
        raise ValueError(
            "The momentum-resolved operand is missing a momentum required by the contract space."
        ) from exc


def _validate_momentum_block_tensor(tensor: Tensor) -> None:
    """Validate the fixed symbolic layout of a momentum block tensor."""
    if tensor.rank() != 3:
        raise ValueError("MomentumBlockTensor must have exactly 3 dimensions.")
    K, B1, B2 = tensor.dims
    if not isinstance(K, MomentumBlockSpace):
        raise ValueError(
            "The first dimension of MomentumBlockTensor must be a MomentumBlockSpace."
        )
    if not isinstance(B1, StateSpace) or not isinstance(B2, StateSpace):
        raise ValueError(
            "The second and third dimensions of MomentumBlockTensor must be StateSpaces."
        )


def _require_state_space(
    dim: object, *, axis_name: str, operand_name: str
) -> StateSpace:
    """Return `dim` as a state space or raise an operand-specific error."""
    if not isinstance(dim, StateSpace):
        raise ValueError(
            f"The {axis_name} dimension of the {operand_name} operand must be a StateSpace."
        )
    return dim


def _pair_space(pairs: tuple[tuple[Momentum, Momentum], ...]) -> MomentumBlockSpace:
    """Build a contiguous [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace] from ordered pairs."""
    return MomentumBlockSpace(
        structure=OrderedDict((pair, i) for i, pair in enumerate(pairs))
    )


def _momentum_space(momentums: tuple[Momentum, ...]) -> MomentumSpace:
    """Build a contiguous [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] from ordered momenta."""
    return MomentumSpace(structure=OrderedDict((k, i) for i, k in enumerate(momentums)))


@need_validation(_validate_momentum_block_tensor)
@strict_dims
@dataclass(frozen=True, eq=False)
class MomentumBlockTensor(Tensor):
    """
    Rank-3 tensor subtype for momentum-labelled matrix blocks.

    A [`MomentumBlockTensor`][qten.MomentumBlockTensor]
    stores matrix blocks on its last two axes and a
    [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace]
    on axis `0`. The common layout is
    `(MomentumBlockSpace, StateSpace, StateSpace)`.

    Operations such as `transpose(1, 2)` and `h(1, 2)` are specialized so the
    momentum-pair metadata is updated together with the matrix-leg swap.

    Notes
    -----
    This subtype does not support arbitrary axis-reordering operations.

    Valid reorderings: `transpose(1, 2)`, `permute(0, 2, 1)`, `h(1, 2)`, and
    `h(-2, -1)`.
    Invalid reorderings: `transpose(0, 1)`, `transpose(0, 2)`, and any
    `permute(...)` that moves axis `0` away from the front.

    The reason is semantic, not just shape-related: axis `0` stores
    momentum-pair labels whose orientation must track the left/right matrix
    legs. Only swapping the two matrix axes has a well-defined update rule for
    those labels.
    """

    def __post_init__(self):
        """
        Finalize construction.

        The base [`Tensor`][qten.linalg.tensors.Tensor] post-init is executed
        so any forced-device construction logic still applies.
        """
        super().__post_init__()

    def __getitem__(self, key: Any) -> Tensor:
        """
        Index the tensor and preserve the block subtype when the layout survives.

        This delegates all indexing semantics to
        [`Tensor.__getitem__`][qten.linalg.tensors.Tensor.__getitem__], then
        re-wraps the result as a [`MomentumBlockTensor`][qten.MomentumBlockTensor]
        only when the indexed output still satisfies the fixed
        `(MomentumBlockSpace, StateSpace, StateSpace)` layout. Selections that
        drop an axis or otherwise break that invariant still return a plain
        [`Tensor`][qten.linalg.tensors.Tensor].
        """
        result = super().__getitem__(key)
        try:
            return MomentumBlockTensor(data=result.data, dims=result.dims)
        except ValueError:
            return result

    def __repr__(self) -> str:
        """
        Return a compact developer-facing representation of the tensor.

        This mirrors [`Tensor.__repr__`][qten.linalg.tensors.Tensor.__repr__]
        while preserving the concrete subtype name.
        """
        device_type = self.data.device.type
        device = "GPU" if device_type in {"cuda", "mps"} else "CPU"
        if self.dims:
            shape = ", ".join(f"{type(dim).__name__}:{dim.dim}" for dim in self.dims)
            shape_repr = f"({shape})"
        else:
            shape_repr = "()"
        return (
            f"<{device} {type(self).__name__} "
            f"grad={self.data.requires_grad} shape={shape_repr}>"
        )

    __str__ = __repr__


# mypy does not model multimethod's dynamic .register API.
@permute.register  # type: ignore[attr-defined]
def _(
    tensor: MomentumBlockTensor, *order: int | tuple[int, ...] | list[int]
) -> MomentumBlockTensor:
    """
    Permute a momentum block tensor while preserving block-axis semantics.

    The special case `order == (0, 2, 1)` swaps the matrix legs and therefore
    also reverses each momentum pair `(k1, k2) -> (k2, k1)` on the leading
    [`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace].
    Other permutations reuse the generic `Tensor` metadata permutation and then
    rely on the subtype validator to reject unsupported layouts.
    """
    normalized: Tuple[int, ...]
    if len(order) == 1 and isinstance(order[0], (tuple, list)):
        normalized = tuple(order[0])
    else:
        normalized = cast(Tuple[int, ...], tuple(order))

    if len(normalized) != tensor.rank():
        raise ValueError(
            f"Permutation order length {len(normalized)} does not match tensor dimensions {tensor.rank()}!"
        )

    result = cast(
        MomentumBlockTensor,
        replace(
            tensor,
            data=tensor.data.permute(normalized),
            dims=tuple(tensor.dims[i] for i in normalized),
        ),
    )

    if normalized == (0, 2, 1):
        return cast(
            MomentumBlockTensor,
            replace(
                result,
                dims=(
                    cast(MomentumBlockSpace, tensor.dims[0]).transposed(),
                    result.dims[1],
                    result.dims[2],
                ),
            ),
        )
    return result


@transpose.register  # type: ignore[attr-defined]
def _(tensor: MomentumBlockTensor, dim0: int, dim1: int) -> MomentumBlockTensor:
    """
    Transpose a momentum block tensor via its specialized permutation rule.

    Only matrix-leg swaps are supported in practice. `transpose(1, 2)` is the
    meaningful case and updates the leading momentum-pair axis from `(k1, k2)`
    to `(k2, k1)`. Transposes involving axis `0` are expected to fail because
    they violate the fixed `(MomentumBlockSpace, StateSpace, StateSpace)`
    layout.
    """
    order = list(range(tensor.rank()))
    order[dim0], order[dim1] = order[dim1], order[dim0]
    return permute(tensor, tuple(order))


@Operable.__matmul__.register  # type: ignore[attr-defined]
def _(self: MomentumBlockTensor, other: Tensor) -> MomentumBlockTensor:
    """
    Contract a band-pair tensor with a momentum-resolved operator on the right.

    `self` stores matrix blocks labelled by momentum pairs `(k1, k2)` on its
    first axis. This multiplication applies a right operand defined on single
    momenta `k2` by selecting, for each pair in `self`, the block from `other`
    whose momentum matches that pair's second component. The selected blocks are
    then multiplied with one batched `torch.matmul`.

    Parameters
    ----------
    self : MomentumBlockTensor
        Left operand with dims `(MomentumBlockSpace, StateSpace,
        StateSpace)`.
    other : Tensor
        Right operand with dims `(MomentumSpace, StateSpace, StateSpace)`.

    Returns
    -------
    MomentumBlockTensor
        Tensor with dims `(self.dims[0], self.dims[1], other.dims[2])`.

    Raises
    ------
    ValueError
        If `other` is not rank-3, if its first dim is not a
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace], or if any
        momentum needed from `self` is missing from `other`.
    """
    if other.rank() != 3:
        raise ValueError(
            "MomentumBlockTensor @ Tensor requires the right operand to have exactly 3 dimensions."
        )

    other_k, other_in, other_out = other.dims
    if not isinstance(other_k, MomentumSpace):
        raise ValueError(
            "The first dimension of the right operand must be a MomentumSpace."
        )
    other_in = _require_state_space(other_in, axis_name="second", operand_name="right")
    other_out = _require_state_space(other_out, axis_name="third", operand_name="right")

    other = other.align(1, self.dims[2])

    contract_space = cast(MomentumBlockSpace, self.dims[0])
    left_in = cast(StateSpace, self.dims[1])
    gather_indices = _contract_gather_indices(
        contract_space, other_k, 1, device=other.data.device
    )
    gathered = other.data.index_select(0, gather_indices)
    left_data, right_data = _promote_matmul_operands(self.data, gathered)
    data = torch.matmul(left_data, right_data)
    return MomentumBlockTensor(
        data=data,
        dims=(contract_space, left_in, other_out),
    )


@Operable.__matmul__.register  # type: ignore[attr-defined]
def _(self: Tensor, other: MomentumBlockTensor) -> MomentumBlockTensor:
    """
    Contract a momentum-resolved operator with a band-pair tensor on the right.

    `other` stores matrix blocks labelled by momentum pairs `(k1, k2)` on its
    first axis. This multiplication applies a left operand defined on single
    momenta `k1` by selecting, for each pair in `other`, the block from `self`
    whose momentum matches that pair's first component. The selected blocks are
    then multiplied with one batched `torch.matmul`.

    Parameters
    ----------
    self : Tensor
        Left operand with dims `(MomentumSpace, StateSpace, StateSpace)`.
    other : MomentumBlockTensor
        Right operand with dims `(MomentumBlockSpace, StateSpace,
        StateSpace)`.

    Returns
    -------
    MomentumBlockTensor
        Tensor with dims `(other.dims[0], self.dims[1], other.dims[2])`.

    Raises
    ------
    ValueError
        If `self` is not rank-3, if its first dim is not a
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace], or if any
        momentum needed from `other` is missing from `self`.
    """
    if self.rank() != 3:
        raise ValueError(
            "Tensor @ MomentumBlockTensor requires the left operand to have exactly 3 dimensions."
        )

    self_k, self_out, self_contract = self.dims
    if not isinstance(self_k, MomentumSpace):
        raise ValueError(
            "The first dimension of the left operand must be a MomentumSpace."
        )
    self_out = _require_state_space(self_out, axis_name="second", operand_name="left")
    self_contract = _require_state_space(
        self_contract, axis_name="third", operand_name="left"
    )

    self = self.align(2, other.dims[1])

    contract_space = cast(MomentumBlockSpace, other.dims[0])
    right_out = cast(StateSpace, other.dims[2])
    gather_indices = _contract_gather_indices(
        contract_space, self_k, 0, device=self.data.device
    )
    gathered = self.data.index_select(0, gather_indices)
    left_data, right_data = _promote_matmul_operands(gathered, other.data)
    data = torch.matmul(left_data, right_data)
    return MomentumBlockTensor(
        data=data,
        dims=(contract_space, self_out, right_out),
    )


def _middle_ids(
    left_space: MomentumSpace,
    left_idx: np.ndarray,
    right_space: MomentumSpace,
    right_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Integer ids for the shared middle momentum, or ``None`` if not rational."""
    if left_space is right_space or left_space == right_space:
        return left_idx.astype(np.int64, copy=False), right_idx.astype(
            np.int64, copy=False
        )
    left_reduced = _reduced_momentum_pq(left_space)
    right_reduced = _reduced_momentum_pq(right_space)
    if (
        left_reduced is None
        or right_reduced is None
        or left_reduced[0] != right_reduced[0]
    ):
        return None
    left_rows = np.concatenate(
        [
            left_reduced[1][left_idx.astype(np.int64, copy=False)],
            left_reduced[2][left_idx.astype(np.int64, copy=False)],
        ],
        axis=1,
    )
    right_rows = np.concatenate(
        [
            right_reduced[1][right_idx.astype(np.int64, copy=False)],
            right_reduced[2][right_idx.astype(np.int64, copy=False)],
        ],
        axis=1,
    )
    left_keys = _void_keys(left_rows)
    right_keys = _void_keys(right_rows)
    universe = np.unique(np.concatenate([left_keys, right_keys]))
    return np.searchsorted(universe, left_keys), np.searchsorted(universe, right_keys)


def _pair_ranks(
    left_idx: np.ndarray, right_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """First-seen ranks of ``(left_idx, right_idx)`` and the kept row positions."""
    stacked = np.stack(
        [left_idx.astype(np.int64, copy=False), right_idx.astype(np.int64, copy=False)],
        axis=1,
    )
    keys = _void_keys(stacked)
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    change = np.empty(sorted_keys.shape[0], dtype=bool)
    change[0] = True
    if sorted_keys.shape[0] > 1:
        change[1:] = sorted_keys[1:] != sorted_keys[:-1]
    first_positions = np.sort(order[change])
    unique_keys = keys[first_positions]
    sorter = np.argsort(unique_keys, kind="mergesort")
    rank = sorter[np.searchsorted(unique_keys[sorter], keys)]
    return rank, first_positions


def _expand_matches(
    mid_left: np.ndarray, mid_right: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Left/right row pairs whose middle ids match, in left-then-right order."""
    if mid_right.size and np.unique(mid_right).size == mid_right.size:
        slot = np.full(int(mid_right.max()) + 1, -1, dtype=np.int64)
        slot[mid_right] = np.arange(mid_right.shape[0], dtype=np.int64)
        partner = np.full(mid_left.shape[0], -1, dtype=np.int64)
        in_slot = (mid_left >= 0) & (mid_left < slot.shape[0])
        partner[in_slot] = slot[mid_left[in_slot]]
        chosen = np.flatnonzero(partner >= 0)
        return chosen.astype(np.int64), partner[chosen]
    order = np.argsort(mid_right, kind="mergesort")
    sorted_mids = mid_right[order]
    starts = np.searchsorted(sorted_mids, mid_left, side="left")
    ends = np.searchsorted(sorted_mids, mid_left, side="right")
    counts = ends - starts
    total = int(counts.sum())
    if total == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    left_rows = np.repeat(np.arange(mid_left.shape[0], dtype=np.int64), counts)
    intra = np.arange(total, dtype=np.int64) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    right_rows = order[np.repeat(starts, counts) + intra]
    return left_rows, right_rows


def _pairs_are_diagonal(
    left_space: MomentumSpace,
    left_idx: np.ndarray,
    right_space: MomentumSpace,
    right_idx: np.ndarray,
) -> bool:
    if left_idx.shape != right_idx.shape:
        return False
    if left_space is right_space or left_space == right_space:
        return bool(np.array_equal(left_idx, right_idx))
    left_reduced = _reduced_momentum_pq(left_space)
    right_reduced = _reduced_momentum_pq(right_space)
    if (
        left_reduced is None
        or right_reduced is None
        or left_reduced[0] != right_reduced[0]
    ):
        return False
    left_at = left_idx.astype(np.int64, copy=False)
    right_at = right_idx.astype(np.int64, copy=False)
    return bool(
        np.array_equal(left_reduced[1][left_at], right_reduced[1][right_at])
        and np.array_equal(left_reduced[2][left_at], right_reduced[2][right_at])
    )


def _lazy_block_product(
    self: "MomentumBlockTensor",
    other: "MomentumBlockTensor",
    left_space: MomentumBlockSpace,
    right_space: MomentumBlockSpace,
    left_out: StateSpace,
    right_out: StateSpace,
) -> Tensor | None:
    """Compose two lazy block tensors without building momentum pairs."""
    left_block = lazy_momentum_block(left_space)
    right_block = lazy_momentum_block(right_space)
    if left_block is None or right_block is None:
        return None
    mids = _middle_ids(
        left_block.right_space,
        left_block.right_idx,
        right_block.left_space,
        right_block.left_idx,
    )
    if mids is None:
        return None
    mid_left, mid_right = mids
    if mid_left.size == 0 or mid_right.size == 0:
        matched_left = np.zeros((0,), dtype=np.int64)
        matched_right = np.zeros((0,), dtype=np.int64)
    else:
        matched_left, matched_right = _expand_matches(mid_left, mid_right)
    if matched_left.size == 0:
        empty = MomentumBlockSpace.from_indexed_pairs(
            left_block.left_space,
            right_block.right_space,
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
        return MomentumBlockTensor(
            data=self.data.new_zeros((0, left_out.dim, right_out.dim)),
            dims=(empty, left_out, right_out),
        )
    out_left = left_block.left_idx[matched_left]
    out_right = right_block.right_idx[matched_right]
    ranks, kept = _pair_ranks(out_left, out_right)
    unique_left = out_left[kept]
    unique_right = out_right[kept]
    left_gather = torch.as_tensor(
        matched_left, dtype=torch.long, device=self.data.device
    )
    right_gather = torch.as_tensor(
        matched_right, dtype=torch.long, device=other.data.device
    )
    out_index = torch.as_tensor(ranks, dtype=torch.long, device=self.data.device)
    data = _accumulate_pair_products(
        self.data,
        other.data,
        left_gather,
        right_gather,
        out_index,
        int(kept.shape[0]),
        left_out.dim,
        right_out.dim,
    )
    if _pairs_are_diagonal(
        left_block.left_space, unique_left, right_block.right_space, unique_right
    ):
        momentum_space = left_block.left_space[[int(index) for index in unique_left]]
        return Tensor(data=data, dims=(momentum_space, left_out, right_out))
    contract_space = MomentumBlockSpace.from_indexed_pairs(
        left_block.left_space,
        right_block.right_space,
        unique_left,
        unique_right,
    )
    return MomentumBlockTensor(data=data, dims=(contract_space, left_out, right_out))


@Operable.__matmul__.register  # type: ignore[attr-defined]
def _(self: MomentumBlockTensor, other: MomentumBlockTensor) -> Tensor:
    """
    Compose two band-pair tensors through their shared middle momentum.

    For each left block labelled `(k1, k2)` and right block labelled `(k2, k3)`,
    this computes the matrix product of those blocks and accumulates the result
    into output pair `(k1, k3)`. Contributions landing on the same output pair
    are summed. If every surviving output pair is diagonal `(k, k)`, the pair
    axis is collapsed to a standard `MomentumSpace`.

    Parameters
    ----------
    self : MomentumBlockTensor
        Left operand with dims `(MomentumBlockSpace, StateSpace,
        StateSpace)`.
    other : MomentumBlockTensor
        Right operand with dims `(MomentumBlockSpace, StateSpace,
        StateSpace)`.

    Returns
    -------
    Tensor
        Either a `MomentumBlockTensor` with dims
        `(MomentumBlockSpace, self.dims[1], other.dims[2])`, or a plain
        `Tensor` with dims `(MomentumSpace, self.dims[1], other.dims[2])` when
        every output pair is diagonal.
    """
    other = other.align(1, self.dims[2])

    left_space = cast(MomentumBlockSpace, self.dims[0])
    left_out = cast(StateSpace, self.dims[1])
    right_space = cast(MomentumBlockSpace, other.dims[0])
    right_out = cast(StateSpace, other.dims[2])
    lazy_product = _lazy_block_product(
        self, other, left_space, right_space, left_out, right_out
    )
    if lazy_product is not None:
        return lazy_product
    left_pairs = tuple(left_space.structure.keys())
    right_pairs = tuple(right_space.structure.keys())

    right_by_start: dict[Momentum, list[int]] = {}
    for right_idx, (k2, _) in enumerate(right_pairs):
        right_by_start.setdefault(k2, []).append(right_idx)

    left_indices: list[int] = []
    right_indices: list[int] = []
    output_indices: list[int] = []
    output_pairs: list[tuple[Momentum, Momentum]] = []
    output_lookup: dict[tuple[Momentum, Momentum], int] = {}

    for left_idx, (k1, k2) in enumerate(left_pairs):
        for right_idx in right_by_start.get(k2, ()):
            out_pair = (k1, right_pairs[right_idx][1])
            out_idx = output_lookup.get(out_pair)
            if out_idx is None:
                out_idx = len(output_pairs)
                output_lookup[out_pair] = out_idx
                output_pairs.append(out_pair)
            left_indices.append(left_idx)
            right_indices.append(right_idx)
            output_indices.append(out_idx)

    if not output_pairs:
        empty_space = _pair_space(tuple())
        return MomentumBlockTensor(
            data=self.data.new_zeros((0, left_out.dim, right_out.dim)),
            dims=(empty_space, left_out, right_out),
        )

    left_gather = torch.tensor(left_indices, dtype=torch.long, device=self.data.device)
    right_gather = torch.tensor(
        right_indices, dtype=torch.long, device=other.data.device
    )
    out_index = torch.tensor(output_indices, dtype=torch.long, device=self.data.device)
    data = _accumulate_pair_products(
        self.data,
        other.data,
        left_gather,
        right_gather,
        out_index,
        len(output_pairs),
        left_out.dim,
        right_out.dim,
    )

    output_pairs_tuple = tuple(output_pairs)
    if all(k1 == k2 for k1, k2 in output_pairs_tuple):
        momentum_space = _momentum_space(tuple(k1 for k1, _ in output_pairs_tuple))
        return Tensor(data=data, dims=(momentum_space, left_out, right_out))

    contract_space = _pair_space(output_pairs_tuple)
    return MomentumBlockTensor(
        data=data,
        dims=(contract_space, left_out, right_out),
    )
