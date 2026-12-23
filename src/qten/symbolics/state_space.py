"""
Indexed symbolic state-space containers.

This module defines ordered finite state spaces used as tensor dimensions in
QTen. [`StateSpace`][qten.symbolics.state_space.StateSpace] stores arbitrary
spatial or symbolic elements with stable integer indices, while specialized
spaces such as [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace],
[`MomentumBlockSpace`][qten.symbolics.state_space.MomentumBlockSpace], and
[`BzPath`][qten.symbolics.state_space.BzPath] describe reciprocal-space grids,
momentum-pair block axes, and paths.

Repository usage
----------------
Use state spaces as labelled tensor dimensions and as the finite index sets
that connect symbolic geometry to numeric tensor data. Hilbert-space basis
objects live in [`qten.symbolics.hilbert_space`][qten.symbolics.hilbert_space].
"""

from dataclasses import dataclass, replace, field
from typing import Any, Callable, NamedTuple, Tuple, TypeVar, Generic, Union, Self, cast
from typing_extensions import override
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from functools import lru_cache
from itertools import islice
import math
import os

import numpy as np
import sympy as sy
from multimethod import multimethod

from ..abstracts import Convertible, Operable, Span
from ..validations import need_validation
from ..geometries import Lattice, Momentum, ReciprocalLattice
from ..geometries.spatials import Spatial
from ..precision import get_precision_config

# Instance caches. They are not dataclass fields, so they stay out of
# init, repr, compare, and replace(). Pickle drops them and rebuilds on use.
_CACHE_ELEMENTS = "_qten_elements"
_CACHE_HASH = "_qten_hash"
_CACHE_RECIPROCAL = "_qten_reciprocal"
_CACHE_FRACTIONAL = "_qten_fractional"
_CACHE_REDUCED = "_qten_reduced_pq"
_MATERIALIZED_STRUCTURE = "_materialized_structure"
_EAGER_STRUCTURE = "_eager_structure"
_CACHE_ATTRS = (
    _CACHE_ELEMENTS,
    _CACHE_HASH,
    _CACHE_RECIPROCAL,
    _CACHE_FRACTIONAL,
    _CACHE_REDUCED,
)


def _materialize_forbidden() -> bool:
    flag = os.environ.get("QTEN_FORBID_MOMENTUM_MATERIALIZE", "")
    return flag.strip().lower() in {"1", "true", "on"}


def _canonical_reduced_pq(
    numerators: np.ndarray, denoms: np.ndarray | tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Irreducible ``(p, q)`` with ``q > 0`` and ``p`` in ``[0, q)``.

    Used for periodic Brillouin-zone rational meshes whose coordinates are
    defined modulo the reciprocal lattice. ``gcd(0, q) = q``, so a zero
    coordinate is stored as ``p = 0``, ``q = 1``.
    """
    nums = np.asarray(numerators, dtype=np.int64)
    dens = np.broadcast_to(np.asarray(denoms, dtype=np.int64), nums.shape)
    dens = np.ascontiguousarray(dens)
    nums = np.mod(nums, dens)
    gcd = np.gcd(nums, dens)
    reduced_p = np.ascontiguousarray(nums // gcd, dtype=np.int64)
    reduced_q = np.ascontiguousarray(dens // gcd, dtype=np.int64)
    return reduced_p, reduced_q


def _exact_reduced_pq(
    numerators: np.ndarray, denoms: np.ndarray | tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Exact irreducible ``(p, q)`` with ``q > 0`` and no modulo wrapping.

    Preserves distinct raw momentum coordinates (such as ``-1/2`` vs ``+1/2``
    or ``0`` vs ``1`` on band paths) while matching ``_canonical_reduced_pq``
    byte-for-byte whenever all coordinates already lie in ``[0, 1)``.
    """
    nums = np.asarray(numerators, dtype=np.int64)
    dens = np.broadcast_to(np.asarray(denoms, dtype=np.int64), nums.shape)
    dens = np.ascontiguousarray(dens)
    gcd = np.gcd(np.abs(nums), dens)
    reduced_p = np.ascontiguousarray(nums // gcd, dtype=np.int64)
    reduced_q = np.ascontiguousarray(dens // gcd, dtype=np.int64)
    return reduced_p, reduced_q


def _rational_space_hash(
    reciprocal: ReciprocalLattice, reduced_p: np.ndarray, reduced_q: np.ndarray
) -> int:
    return hash(
        (
            reciprocal,
            reduced_p.shape,
            reduced_p.tobytes(),
            reduced_q.tobytes(),
        )
    )


def _void_keys(numerators: np.ndarray) -> np.ndarray:
    """Pack each row into one void key so integer points can be searched."""
    packed = np.ascontiguousarray(numerators, dtype=np.int64)
    if packed.shape[0] == 0:
        width = packed.shape[1] * packed.dtype.itemsize if packed.ndim == 2 else 1
        return np.empty((0,), dtype=np.dtype((np.void, max(width, 1))))
    width = packed.shape[1] * packed.dtype.itemsize
    return packed.view(np.dtype((np.void, width))).ravel()


def _first_indices(keys: np.ndarray) -> np.ndarray:
    """Indices of the first occurrence of each key, in original order."""
    if keys.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    change = np.empty(sorted_keys.shape[0], dtype=bool)
    change[0] = True
    if sorted_keys.shape[0] > 1:
        change[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return np.sort(order[change])


def _keys_found(sorted_keys: np.ndarray, query: np.ndarray) -> np.ndarray:
    if query.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    if sorted_keys.shape[0] == 0:
        return np.zeros((query.shape[0],), dtype=bool)
    position = np.searchsorted(sorted_keys, query)
    valid = position < sorted_keys.shape[0]
    found = np.zeros(query.shape[0], dtype=bool)
    found[valid] = sorted_keys[position[valid]] == query[valid]
    return found


T = TypeVar("T")


def _check_contiguous_indices(s: "StateSpace") -> None:
    """
    Validator function to check that a state space's structure indices are contiguous.

    This is a standalone function version of `ValidateContiguousIndices.validate`
    for use in `@need_validation` without needing to define a separate class.
    """
    if any(value != index for index, value in enumerate(s.structure.values())):
        raise ValueError(
            "StateSpace.structure values must match insertion order as contiguous "
            "indices 0..n-1."
        )


@need_validation(_check_contiguous_indices)
@dataclass(frozen=True)
class StateSpace(Spatial, Convertible, Generic[T], Span[T]):
    """
    [`StateSpace`][qten.symbolics.state_space.StateSpace] is a collection of indices with additional information attached to the elements,
    for the case of TNS there are only two types of state spaces: [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] and [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace].
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] is needed because some tensors are better represented in momentum space, e.g. Hamiltonians
    with translational symmetry, while [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] is needed to represent local degrees of freedom, e.g. spin or fermionic modes.

    Attributes
    ----------
    structure : OrderedDict[Spatial, int]
        An ordered dictionary mapping each spatial component (e.g., [`Offset`][qten.geometries.spatials.Offset],
        Momentum) to its single flattened index.

    dim : int
        The total dimension of the state space, calculated as the count of elements regardless of their lengths.
    """

    structure: OrderedDict[T, int]
    """
    An ordered dictionary mapping each spatial component (e.g., `Offset`,
    `Momentum`) to its single flattened index.
    """

    @property
    def dim(self) -> int:
        """The total size of the vector space."""
        return len(self.structure)

    @override
    def elements(self) -> Tuple[T, ...]:
        """Return the spatial elements as a tuple.

        The tuple is cached on the instance. ``dataclasses.replace`` and
        unpickling start from an empty cache.
        """
        cached = self.__dict__.get(_CACHE_ELEMENTS)
        if cached is None:
            cached = tuple(self.structure.keys())
            object.__setattr__(self, _CACHE_ELEMENTS, cached)
        return cached

    def __len__(self) -> int:
        """Return the number of spatial elements."""
        return len(self.structure)

    def __iter__(self) -> Iterator[T]:
        """Iterate over spatial elements."""
        return iter(self.structure.keys())

    def __eq__(self, other: object) -> bool:
        """Return whether two spaces have the same ordered structure."""
        if self is other:
            return True
        if other.__class__ is not self.__class__:
            return NotImplemented
        if len(self.structure) != len(other.structure):
            return False
        return self.structure == other.structure

    def __hash__(self) -> int:
        """
        Return a hash derived from the ordered state-space structure.

        The hash is computed from `tuple(self.structure.items())`, so it
        depends on both the spatial elements and their stored integer indices in
        insertion order. Two state spaces with the same elements but a different
        order, or with the same elements mapped to different integer positions,
        intentionally produce different hashes.

        This custom implementation is required because `structure` is an
        `OrderedDict`, which is mutable and unhashable by itself. The state-space
        dataclasses are frozen, so the tuple snapshot is stable as long as the
        contained spatial elements are themselves hashable and immutable.

        Returns
        -------
        int
            Hash value for the ordered `(element, index)` mapping.
        """
        if _CACHE_HASH in self.__dict__:
            return self.__dict__[_CACHE_HASH]
        digest = hash(tuple(self.structure.items()))
        object.__setattr__(self, _CACHE_HASH, digest)
        return digest

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the logical fields and drop derived caches."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if key not in _CACHE_ATTRS
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled space, including checkpoints written without caches."""
        if not isinstance(state, dict):
            raise TypeError(f"StateSpace state must be a dict, got {type(state)!r}.")
        restored = {
            key: value for key, value in state.items() if key not in _CACHE_ATTRS
        }
        object.__setattr__(self, "__dict__", restored)

    def __getitem__(
        self, key: Union[int, slice, range, Sequence[int]]
    ) -> Union[T, "StateSpace[T]"]:
        """
        Index into the state-space by element position.

        Supported forms
        ---------------
        `space[i]` returns a single spatial element by position, including
        negative indices. `space[start:stop:step]` returns a new space with the
        selected elements in slice order. `space[range(...)]` returns a new
        space with the range-selected elements. `space[[i, j, ...]]` returns a
        new space with elements in explicit index order.

        Parameters
        ----------
        key : Union[int, slice, range, Sequence[int]]
            Index selector. Sequences must contain unique integers; negative
            integers are normalized relative to `len(self)`.

        Returns
        -------
        Spatial or StateSpace
            A spatial element for `int` indexing, otherwise a new instance of the
            same class containing the selected elements. Any extra dataclass fields
            on subclasses are preserved in the returned instance.

        Raises
        ------
        IndexError
            If an integer index is out of bounds.
        TypeError
            If `key` is not an `int`, `slice`, `range`, or sequence of integers.
        ValueError
            If a sequence selector contains duplicate indices.
        """
        if isinstance(key, int):
            if key < 0:
                key += len(self.structure)
            if key < 0 or key >= len(self.structure):
                raise IndexError("StateSpace index out of range")
            return next(islice(self.structure.keys(), key, None))
        if isinstance(key, slice):
            keys = tuple(self.structure.keys())[key]
            new_structure = OrderedDict((k, self.structure[k]) for k in keys)
            return replace(self, structure=restructure(new_structure))
        if isinstance(key, range):
            keys = tuple(self.structure.keys())
            new_structure = OrderedDict((keys[i], self.structure[keys[i]]) for i in key)
            return replace(self, structure=restructure(new_structure))
        if isinstance(key, Sequence) and not isinstance(key, (str, bytes)):
            keys = tuple(self.structure.keys())
            indices: list[int] = []
            seen = set()
            for idx in key:
                if isinstance(idx, bool) or not isinstance(idx, int):
                    raise TypeError(
                        "StateSpace sequence indices must contain only integers"
                    )
                normalized = idx
                if normalized < 0:
                    normalized += len(keys)
                if normalized < 0 or normalized >= len(keys):
                    raise IndexError("StateSpace index out of range")
                if normalized in seen:
                    raise ValueError("StateSpace sequence indices must be unique")
                seen.add(normalized)
                indices.append(normalized)
            new_structure = OrderedDict(
                (keys[i], self.structure[keys[i]]) for i in indices
            )
            return replace(self, structure=restructure(new_structure))
        raise TypeError(
            "StateSpace indices must be int, slice, range, or a sequence of ints, "
            f"not {type(key)}"
        )

    def same_rays(self, other: "StateSpace") -> bool:
        """
        Check if this state space has the same rays as another, i.e., they have the same set of spatial keys regardless of order.

        Parameters
        ----------
        other : StateSpace
            The other state space to compare against.

        Returns
        -------
        bool
            True if both state spaces have the same rays, `False` otherwise.
        """
        return same_rays(self, other)

    def map(self, func: Callable[[T], T]) -> "Self":
        """
        Map the spatial elements of this state space using a provided function.

        Parameters
        ----------
        func : Callable[[T], T]
            A function that takes a spatial element and returns a transformed spatial element.

        Returns
        -------
        Self
            A new state space with the transformed spatial elements.
        """
        new_structure = OrderedDict()
        for k, s in self.structure.items():
            new_k = func(k)
            new_structure[new_k] = s
        return replace(self, structure=restructure(new_structure))

    def filter(self, pred: Callable[[T], bool]) -> "Self":
        """
        Return the subspace containing elements where `pred(element)` is `True`.

        Parameters
        ----------
        pred : Callable[[T], bool]
            Predicate applied to each element in basis order.

        Returns
        -------
        Self
            A new state space of the same concrete type containing only the
            selected elements, with indices repacked contiguously.
        """
        new_structure = OrderedDict(
            (k, s) for k, s in self.structure.items() if pred(k)
        )
        return replace(self, structure=restructure(new_structure))

    @multimethod
    def extract(self, info_type: type[Any]) -> Any:
        """
        Extract an object implied by the elements of this state space.

        Subclasses may register specialized implementations for supported
        target types.

        Parameters
        ----------
        info_type : type[Any]
            Type of metadata or object to extract from this state space.

        Returns
        -------
        Any
            Extracted object produced by a registered specialization.

        Raises
        ------
        NotImplementedError
            If no extraction rule is registered for `info_type`.
        """
        raise NotImplementedError(
            f"Extraction of {info_type} from {type(self)} is not supported!"
        )


@StateSpace.add_conversion(StateSpace)
def _(s: StateSpace) -> StateSpace:
    """Identity conversion to allow mapping between different StateSpace subclasses."""
    return s


def restructure(
    structure: OrderedDict[T, int],
) -> OrderedDict[T, int]:
    """
    Return a new `OrderedDict` with contiguous, ordered integer indices.

    Parameters
    ----------
    structure : OrderedDict[Spatial, int]
        The original structure with possibly non-contiguous indices.

    Returns
    -------
    OrderedDict[Spatial, int]
        The restructured `OrderedDict` with contiguous, ordered indices.
    """
    return OrderedDict((k, i) for i, k in enumerate(structure.keys()))


@lru_cache
def permutation_order(src: "StateSpace", dest: "StateSpace") -> Tuple[int, ...]:
    """
    Return the permutation of `src` sectors needed to match `dest` sector order.

    This returns a per-sector permutation: each entry corresponds to a key in
    `dest.structure` and gives the index of the same key in `src.structure`.
    The mapping is directly index-based on the current [`StateSpace`][qten.symbolics.state_space.StateSpace] structure
    and can be used to reorder sector-aligned data.

    Parameters
    ----------
    src : StateSpace
        The source state space defining the original ordering.
    dest : StateSpace
        The destination state space defining the target ordering.

    Returns
    -------
    Tuple[int, ...]
        Sector indices mapping each key in `dest` to its position in `src`.

    Raises
    ------
    ValueError
        If a destination sector key is missing from the source state space.
    """
    lazy_order = _lazy_index_order(src, dest)
    if lazy_order is not None:
        return lazy_order
    block_order = _lazy_block_index_order(src, dest)
    if block_order is not None:
        return block_order
    src_indices = src.structure
    dest_keys = dest.structure.keys()
    try:
        return tuple(src_indices[k] for k in dest_keys)
    except KeyError:
        missing = [k for k in dest_keys if k not in src_indices]
        raise ValueError(
            "Cannot build permutation order: destination contains keys not present "
            f"in source: {missing}"
        ) from None


@lru_cache
def embedding_order(sub: StateSpace, sup: StateSpace) -> Tuple[int, ...]:
    """
    Return the positions of `sub` elements inside `sup`.

    The returned tuple has one integer for each element of `sub`, in
    `sub.elements()` order. Each integer is the stored basis index of that same
    element in `sup.structure`. This is useful when a tensor axis represents a
    smaller state space and its data must be scattered into, gathered from, or
    aligned against a larger state space.

    For example, if `sup` contains elements `(a, b, c)` with indices
    `(0, 1, 2)` and `sub` contains `(c, a)`, then this function returns
    `(2, 0)`. The result follows the order of `sub`, not the order of `sup`.

    Parameters
    ----------
    sub : StateSpace
        State space whose elements should be located in `sup`.
    sup : StateSpace
        State space providing the reference element-to-index mapping.

    Returns
    -------
    Tuple[int, ...]
        Indices in `sup` corresponding to each element of `sub`, ordered like
        `sub.elements()`.

    Raises
    ------
    ValueError
        If any element of `sub` is not present as a key in `sup.structure`.
    """
    lazy_order = _lazy_index_order(sup, sub)
    if lazy_order is not None:
        return lazy_order
    block_order = _lazy_block_index_order(sup, sub)
    if block_order is not None:
        return block_order
    indices: list[int] = []
    sup_indices = sup.structure
    for key, _ in sub.structure.items():
        if key not in sup_indices:
            raise ValueError(f"Key {key} not found in superspace")
        indices.append(sup_indices[key])
    return tuple(indices)


# TODO: We can put @lru_cache if the hashing of StateSpace is well defined
@multimethod
def same_rays(a: StateSpace, b: StateSpace) -> bool:
    """
    Check whether two state spaces span the same ray representatives.

    Parameters
    ----------
    a : StateSpace
        First state space.
    b : StateSpace
        Second state space.

    Returns
    -------
    bool
        `True` when the two state spaces contain the same set of basis keys,
        ignoring ordering and stored integer indices.
    """
    if a is b:
        return True
    if isinstance(a, MomentumSpace) and isinstance(b, MomentumSpace):
        return _momentum_same_rays(a, b)
    if isinstance(a, MomentumBlockSpace) and isinstance(b, MomentumBlockSpace):
        return _momentum_block_same_rays(a, b)
    if len(a.structure) != len(b.structure):
        return False
    return a.structure.keys() == b.structure.keys()


@Operable.__add__.register
def _(a: StateSpace, b: StateSpace):
    if type(a) is not type(b):
        raise ValueError(
            f"Cannot add StateSpaces of different types: {type(a)} and {type(b)}!"
        )
    combined = _lazy_momentum_combine(a, b, "add")
    if combined is not None:
        return combined
    combined = _lazy_block_combine(a, b, "add")
    if combined is not None:
        return combined
    new_structure = OrderedDict(
        (
            *a.structure.items(),
            *((k, v) for k, v in b.structure.items() if k not in a.structure),
        )
    )
    return type(a)(structure=restructure(new_structure))


@Operable.__sub__.register
def _(a: StateSpace, b: StateSpace):
    if type(a) is not type(b):
        raise ValueError(
            f"Cannot subtract StateSpaces of different types: {type(a)} and {type(b)}!"
        )
    combined = _lazy_momentum_combine(a, b, "sub")
    if combined is not None:
        return combined
    combined = _lazy_block_combine(a, b, "sub")
    if combined is not None:
        return combined
    new_structure = OrderedDict(
        ((k, v) for k, v in a.structure.items() if k not in b.structure)
    )
    return type(a)(structure=restructure(new_structure))


@Operable.__or__.register
def _(a: StateSpace, b: StateSpace):
    return a + b


@Operable.__and__.register
def _(a: StateSpace, b: StateSpace):
    if type(a) is not type(b):
        raise ValueError(
            f"Cannot intersect StateSpaces of different types: {type(a)} and {type(b)}!"
        )
    combined = _lazy_momentum_combine(a, b, "and")
    if combined is not None:
        return combined
    combined = _lazy_block_combine(a, b, "and")
    if combined is not None:
        return combined
    new_structure = OrderedDict(
        ((k, v) for k, v in a.structure.items() if k in b.structure)
    )
    return type(a)(structure=restructure(new_structure))


@Operable.__eq__.register
def _(a: StateSpace, b: StateSpace):
    if isinstance(a, MomentumSpace) and isinstance(b, MomentumSpace):
        return _momentum_spaces_equal(a, b)
    if isinstance(a, MomentumBlockSpace) and isinstance(b, MomentumBlockSpace):
        return _momentum_block_equal(a, b)
    if a is b:
        return True
    if len(a.structure) != len(b.structure):
        return False
    return a.structure == b.structure


@dataclass(frozen=True)
class _LazyMomentumGrid:
    """Compact rational Brillouin mesh: one ``int32`` numerator per coordinate."""

    reciprocal: ReciprocalLattice
    numerators: np.ndarray
    denoms: tuple[int, ...]


@need_validation()
@dataclass(frozen=True, eq=False)
class MomentumSpace(StateSpace[Momentum]):
    """
    Ordered state space of momentum points over one reciprocal lattice.

    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] is the
    reciprocal-space specialization of [`StateSpace`][qten.symbolics.state_space.StateSpace]. Its `structure`
    keys are [`Momentum`][qten.geometries.spatials.Momentum] objects and its
    values are the corresponding integer basis indices.

    Extraction
    ----------
    When all stored momenta belong to one reciprocal lattice,
    [`StateSpace.extract`][qten.symbolics.state_space.StateSpace.extract]
    supports extracting both that
    [`ReciprocalLattice`][qten.geometries.spatials.ReciprocalLattice] and its
    dual [`Lattice`][qten.geometries.spatials.Lattice].

    Notes
    -----
    A positive diagonal PBC mesh is stored as a
    [`_LazyMomentumGrid`][qten.symbolics.state_space._LazyMomentumGrid] and does
    not build a SymPy momentum per sample until ``structure`` is read. Every
    other momentum space keeps the eager ``OrderedDict``.
    """

    @property
    def structure(self) -> OrderedDict[Momentum, int]:
        """Ordered momentum-to-index map.

        Eager spaces return the dictionary stored at construction. A lazy mesh
        builds that dictionary on the first read and caches it. Setting
        ``QTEN_FORBID_MOMENTUM_MATERIALIZE`` turns that first read into an error.
        """
        grid = self.__dict__.get("_lazy")
        if not isinstance(grid, _LazyMomentumGrid):
            return self.__dict__[_EAGER_STRUCTURE]
        cached = self.__dict__.get(_MATERIALIZED_STRUCTURE)
        if isinstance(cached, OrderedDict):
            return cached
        if _materialize_forbidden():
            raise RuntimeError(
                "MomentumSpace materialization forbidden while "
                "QTEN_FORBID_MOMENTUM_MATERIALIZE is set."
            )
        materialized = self._materialize_structure(grid)
        object.__setattr__(self, _MATERIALIZED_STRUCTURE, materialized)
        return materialized

    @structure.setter
    def structure(self, value: OrderedDict[Momentum, int]) -> None:
        object.__setattr__(self, _EAGER_STRUCTURE, value)

    @classmethod
    def from_rational_grid(
        cls,
        reciprocal: ReciprocalLattice,
        numerators: np.ndarray,
        denoms: tuple[int, ...],
    ) -> "MomentumSpace":
        """Build a lazy periodic Brillouin mesh from integer numerators and shared denominators."""
        if len(denoms) == 0 or any(
            isinstance(denom, bool) or not isinstance(denom, (int, np.integer)) or int(denom) <= 0
            for denom in denoms
        ):
            raise ValueError(f"denoms must be positive integers, got {denoms!r}.")
        denoms_tuple = tuple(int(denom) for denom in denoms)
        if any(denom > (1 << 62) for denom in denoms_tuple):
            raise ValueError(f"denoms exceed supported int64 range: {denoms_tuple!r}.")
        raw = np.asarray(numerators)
        if raw.ndim != 2 or raw.shape[1] != len(denoms_tuple):
            raise ValueError(
                f"numerators shape {raw.shape} does not match denoms {denoms_tuple!r}."
            )
        if raw.size > 0 and (
            np.issubdtype(raw.dtype, np.bool_)
            or not np.issubdtype(raw.dtype, np.integer)
        ):
            raise ValueError(
                f"numerators must have integer dtype, got {raw.dtype!r}."
            )
        denoms_i64 = np.asarray(denoms_tuple, dtype=np.int64)
        normalized = np.mod(np.asarray(raw, dtype=np.int64), denoms_i64)
        if normalized.shape[0] > 1:
            unique_keys = _unique_sorted_keys(_void_keys(normalized))
            if unique_keys.shape[0] != normalized.shape[0]:
                raise ValueError(
                    "Duplicate momentum points modulo denoms in MomentumSpace.from_rational_grid."
                )
        target_dtype = (
            np.int32 if max(denoms_tuple) <= int(np.iinfo(np.int32).max) else np.int64
        )
        array = np.array(normalized, dtype=target_dtype, copy=True)
        array.setflags(write=False)
        grid = _LazyMomentumGrid(
            reciprocal=reciprocal,
            numerators=array,
            denoms=denoms_tuple,
        )
        space = cls(structure=OrderedDict())
        object.__setattr__(space, "_lazy", grid)
        object.__setattr__(space, _CACHE_RECIPROCAL, reciprocal)
        return space

    def _materialize_structure(
        self, grid: _LazyMomentumGrid
    ) -> OrderedDict[Momentum, int]:
        structure: OrderedDict[Momentum, int] = OrderedDict()
        for index in range(int(grid.numerators.shape[0])):
            structure[self._momentum_at(grid, index)] = index
        return structure

    def _momentum_at(self, grid: _LazyMomentumGrid, index: int) -> Momentum:
        coords = [
            sy.Rational(int(grid.numerators[index, axis]), int(grid.denoms[axis]))
            for axis in range(len(grid.denoms))
        ]
        momentum = Momentum(
            rep=sy.ImmutableDenseMatrix(len(coords), 1, coords),
            space=grid.reciprocal,
        )
        return momentum.fractional()

    @property
    def dim(self) -> int:
        grid = self.__dict__.get("_lazy")
        if isinstance(grid, _LazyMomentumGrid):
            return int(grid.numerators.shape[0])
        return len(self.__dict__[_EAGER_STRUCTURE])

    def __len__(self) -> int:
        return self.dim

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not MomentumSpace:
            return NotImplemented
        return _momentum_spaces_equal(self, cast(MomentumSpace, other))

    def __hash__(self) -> int:
        """Hash the ordered reduced rationals, or the eager structure.

        A non-empty mesh whose coordinates are all ``Rational`` on one
        reciprocal lattice uses the same digest as a lazy grid, including
        ``24/48`` and ``1/2``. Empty spaces, irrational coordinates, and mixed
        lattices keep the historical structure hash.
        """
        cached = self.__dict__.get(_CACHE_HASH)
        if isinstance(cached, int):
            return cached
        if self.dim == 0:
            digest = hash(())
        else:
            reduced = _reduced_momentum_pq(self)
            if reduced is None:
                digest = StateSpace.__hash__(self)
            else:
                reciprocal, reduced_p, reduced_q = reduced
                digest = _rational_space_hash(reciprocal, reduced_p, reduced_q)
        object.__setattr__(self, _CACHE_HASH, digest)
        return digest

    def __getitem__(
        self, key: Union[int, slice, range, Sequence[int]]
    ) -> Union[Momentum, "MomentumSpace"]:
        grid = self.__dict__.get("_lazy")
        if not isinstance(grid, _LazyMomentumGrid):
            return super().__getitem__(key)
        count = int(grid.numerators.shape[0])
        if isinstance(key, int):
            index = key + count if key < 0 else key
            if index < 0 or index >= count:
                raise IndexError("StateSpace index out of range")
            return self._momentum_at(grid, index)
        if isinstance(key, slice):
            selected = grid.numerators[key]
        elif isinstance(key, range):
            selected = grid.numerators[list(key)]
        elif isinstance(key, np.ndarray):
            if key.ndim != 1 or not np.issubdtype(key.dtype, np.integer):
                raise TypeError(
                    "StateSpace sequence indices must contain only integers"
                )
            raw = key.astype(np.int64, copy=False)
            normalized = np.where(raw < 0, raw + count, raw)
            if np.any((normalized < 0) | (normalized >= count)):
                raise IndexError("StateSpace index out of range")
            if int(np.unique(normalized).size) != int(normalized.size):
                raise ValueError("StateSpace sequence indices must be unique")
            selected = grid.numerators[normalized]
        elif isinstance(key, Sequence) and not isinstance(key, (str, bytes)):
            indices: list[int] = []
            seen: set[int] = set()
            for idx in key:
                if isinstance(idx, bool) or not isinstance(idx, int):
                    raise TypeError(
                        "StateSpace sequence indices must contain only integers"
                    )
                normalized = idx + count if idx < 0 else idx
                if normalized < 0 or normalized >= count:
                    raise IndexError("StateSpace index out of range")
                if normalized in seen:
                    raise ValueError("StateSpace sequence indices must be unique")
                seen.add(normalized)
                indices.append(normalized)
            selected = grid.numerators[np.asarray(indices, dtype=np.int64)]
        else:
            raise TypeError(
                "StateSpace indices must be int, slice, range, or a sequence of ints, "
                f"not {type(key)}"
            )
        return MomentumSpace.from_rational_grid(grid.reciprocal, selected, grid.denoms)

    def __getstate__(self) -> dict[str, Any]:
        grid = self.__dict__.get("_lazy")
        if isinstance(grid, _LazyMomentumGrid):
            return {"_lazy": grid}
        state = {
            key: value
            for key, value in self.__dict__.items()
            if key not in _CACHE_ATTRS and key != _MATERIALIZED_STRUCTURE
        }
        if _EAGER_STRUCTURE in state:
            state["structure"] = state.pop(_EAGER_STRUCTURE)
        state.pop("_lazy", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError(f"StateSpace state must be a dict, got {type(state)!r}.")
        if (
            "_lazy" in state
            and "structure" not in state
            and _EAGER_STRUCTURE not in state
        ):
            grid = state["_lazy"]
            numerators = np.array(grid.numerators, copy=True)
            numerators.setflags(write=False)
            grid = replace(grid, numerators=numerators)
            object.__setattr__(
                self,
                "__dict__",
                {_EAGER_STRUCTURE: OrderedDict(), "_lazy": grid},
            )
            return
        restored = {
            key: value
            for key, value in state.items()
            if key not in _CACHE_ATTRS and key != _MATERIALIZED_STRUCTURE
        }
        if "structure" in restored:
            restored[_EAGER_STRUCTURE] = restored.pop("structure")
        object.__setattr__(self, "__dict__", restored)

    def __str__(self):
        """
        Return a compact momentum-space summary.

        Returns
        -------
        str
            Summary containing the momentum-space dimension.
        """
        return f"MomentumSpace({self.dim})"

    def __repr__(self):
        """
        Return a multiline representation with indexed momentum elements.

        Returns
        -------
        str
            Header plus one line per momentum element in basis order.
        """
        header = f"{str(self)}:\n"
        body = "\t" + "\n\t".join(
            [f"{n}: {k}" for n, k in enumerate(self.structure.keys())]
        )
        return header + body

    def fractional_coords(self) -> np.ndarray:
        """Return cached read-only fractional coordinates of shape ``(N_k, D)``.

        A regular mesh built by [`brillouin_zone`][qten.symbolics.state_space.brillouin_zone]
        stores a NumPy grid directly. Any other momentum space fills the cache
        on the first call. The array is ``float64`` and not writeable.
        """
        cached = self.__dict__.get(_CACHE_FRACTIONAL)
        if isinstance(cached, np.ndarray):
            return cached
        grid = self.__dict__.get("_lazy")
        if isinstance(grid, _LazyMomentumGrid):
            denoms = np.asarray(grid.denoms, dtype=np.float64)
            coords = np.ascontiguousarray(grid.numerators.astype(np.float64) / denoms)
            coords.setflags(write=False)
            object.__setattr__(self, _CACHE_FRACTIONAL, coords)
            return coords
        count = self.dim
        if count == 0:
            coords = np.zeros((0, 0), dtype=np.float64)
        else:
            dimension = int(next(iter(self.structure)).rep.shape[0])
            coords = np.empty((count, dimension), dtype=np.float64)
            for row, momentum in enumerate(self.structure.keys()):
                rep = momentum.rep
                for axis in range(dimension):
                    coords[row, axis] = float(rep[axis, 0])
        coords.setflags(write=False)
        object.__setattr__(self, _CACHE_FRACTIONAL, coords)
        return coords


def mesh_fractional_rows(momenta: MomentumSpace | Sequence[Any]) -> np.ndarray:
    """Fractional coordinates of a reciprocal mesh, one row per momentum.

    A [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] uses its
    cached coordinate array without materializing symbolic keys. A bare
    sequence falls back to the coordinate column of each momentum.
    """
    precision = get_precision_config()
    if isinstance(momenta, MomentumSpace):
        coords = momenta.fractional_coords()
        if coords.dtype == precision.np_float:
            return coords
        return np.asarray(coords, dtype=precision.np_float)
    if len(momenta) == 0:
        return np.zeros((0, 0), dtype=precision.np_float)
    dimension = int(momenta[0].space.dim)
    rows = np.empty((len(momenta), dimension), dtype=precision.np_float)
    for index, momentum in enumerate(momenta):
        rep = momentum.rep
        for axis in range(dimension):
            rows[index, axis] = float(rep[axis, 0])
    return rows


@dataclass(frozen=True)
class _LazyMomentumBlock:
    """Momentum pairs stored as indices into two momentum spaces."""

    left_space: MomentumSpace
    right_space: MomentumSpace
    left_idx: np.ndarray
    right_idx: np.ndarray


def _readonly_block_index(values: np.ndarray, name: str, limit: int) -> np.ndarray:
    array = np.array(values, dtype=np.int64, copy=True).reshape(-1)
    if array.size and (int(array.min()) < 0 or int(array.max()) >= limit):
        raise ValueError(
            f"MomentumBlockSpace {name} is outside the referenced momentum space."
        )
    if array.size and int(array.max()) > np.iinfo(np.int32).max:
        raise ValueError(f"MomentumBlockSpace {name} does not fit in int32.")
    out = np.ascontiguousarray(array, dtype=np.int32)
    out.setflags(write=False)
    return out


@need_validation()
@dataclass(frozen=True, eq=False)
class MomentumBlockSpace(StateSpace[Tuple[Momentum, Momentum]]):
    """
    Ordered state space of momentum-pair block labels.

    Each element is a pair `(k1, k2)` of
    [`Momentum`][qten.geometries.spatials.Momentum] objects. This is useful for
    tensors whose leading axis labels momentum-resolved matrix blocks rather
    than single momentum sectors.

    Besides transposing the pair orientation, this class can project either
    pair component onto a unique
    [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace]. Those
    projections deduplicate repeated momenta while preserving first-seen order,
    which is useful when constructing one-sided Fourier tensors intended to act
    on a [`MomentumBlockTensor`][qten.MomentumBlockTensor] through the
    specialized block-aware matrix multiplication rules.
    """

    @property
    def structure(self) -> OrderedDict[Tuple[Momentum, Momentum], int]:
        """Ordered pair-to-index map.

        A lazy block builds the dictionary on the first read. Setting
        ``QTEN_FORBID_MOMENTUM_MATERIALIZE`` turns that read into an error.
        """
        block = self.__dict__.get("_lazy")
        if not isinstance(block, _LazyMomentumBlock):
            return self.__dict__[_EAGER_STRUCTURE]
        cached = self.__dict__.get(_MATERIALIZED_STRUCTURE)
        if isinstance(cached, OrderedDict):
            return cached
        if _materialize_forbidden():
            raise RuntimeError(
                "MomentumSpace materialization forbidden while "
                "QTEN_FORBID_MOMENTUM_MATERIALIZE is set."
            )
        materialized = self._materialize_structure(block)
        object.__setattr__(self, _MATERIALIZED_STRUCTURE, materialized)
        return materialized

    @structure.setter
    def structure(self, value: OrderedDict[Tuple[Momentum, Momentum], int]) -> None:
        object.__setattr__(self, _EAGER_STRUCTURE, value)

    @classmethod
    def from_indexed_pairs(
        cls,
        left_space: MomentumSpace,
        right_space: MomentumSpace,
        left_idx: np.ndarray,
        right_idx: np.ndarray,
    ) -> "MomentumBlockSpace":
        """Build a lazy block from indices into ``left_space`` and ``right_space``."""
        if not isinstance(left_space, MomentumSpace) or not isinstance(
            right_space, MomentumSpace
        ):
            raise TypeError("Indexed pairs require MomentumSpace factors.")
        left = _readonly_block_index(left_idx, "left_idx", left_space.dim)
        right = _readonly_block_index(right_idx, "right_idx", right_space.dim)
        if left.shape != right.shape:
            raise ValueError(
                "MomentumBlockSpace left_idx and right_idx must have the same length."
            )
        if left.size:
            stacked = np.stack([left.astype(np.int64), right.astype(np.int64)], axis=1)
            keys = _void_keys(stacked)
            if int(_unique_sorted_keys(keys).shape[0]) != int(keys.shape[0]):
                raise ValueError(
                    "MomentumBlockSpace contains duplicate (k1, k2) pairs."
                )
        space = cls(structure=OrderedDict())
        object.__setattr__(
            space,
            "_lazy",
            _LazyMomentumBlock(left_space, right_space, left, right),
        )
        return space

    def _materialize_structure(
        self, block: _LazyMomentumBlock
    ) -> OrderedDict[Tuple[Momentum, Momentum], int]:
        structure: OrderedDict[Tuple[Momentum, Momentum], int] = OrderedDict()
        for index in range(int(block.left_idx.shape[0])):
            pair = (
                block.left_space[int(block.left_idx[index])],
                block.right_space[int(block.right_idx[index])],
            )
            structure[pair] = index
        return structure

    @property
    def dim(self) -> int:
        block = self.__dict__.get("_lazy")
        if isinstance(block, _LazyMomentumBlock):
            return int(block.left_idx.shape[0])
        return len(self.__dict__[_EAGER_STRUCTURE])

    def __len__(self) -> int:
        return self.dim

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not MomentumBlockSpace:
            return NotImplemented
        return _momentum_block_equal(self, cast(MomentumBlockSpace, other))

    def __hash__(self) -> int:
        """Hash ordered reduced pair coordinates, or the eager structure."""
        cached = self.__dict__.get(_CACHE_HASH)
        if isinstance(cached, int):
            return cached
        if self.dim == 0:
            digest = hash(())
        else:
            reduced = _block_rational_rows(self)
            if reduced is None:
                digest = StateSpace.__hash__(self)
            else:
                digest = _block_rational_hash(reduced)
        object.__setattr__(self, _CACHE_HASH, digest)
        return digest

    def __getitem__(
        self, key: Union[int, slice, range, Sequence[int], np.ndarray]
    ) -> Union[Tuple[Momentum, Momentum], "MomentumBlockSpace"]:
        block = self.__dict__.get("_lazy")
        if not isinstance(block, _LazyMomentumBlock):
            return super().__getitem__(key)  # type: ignore[return-value]
        count = int(block.left_idx.shape[0])
        if isinstance(key, int):
            index = key + count if key < 0 else key
            if index < 0 or index >= count:
                raise IndexError("StateSpace index out of range")
            return (
                block.left_space[int(block.left_idx[index])],
                block.right_space[int(block.right_idx[index])],
            )
        if isinstance(key, slice):
            left = block.left_idx[key]
            right = block.right_idx[key]
        elif isinstance(key, (range, Sequence, np.ndarray)) and not isinstance(
            key, (str, bytes)
        ):
            if isinstance(key, np.ndarray):
                if key.ndim != 1 or not np.issubdtype(key.dtype, np.integer):
                    raise TypeError(
                        "StateSpace sequence indices must contain only integers"
                    )
                raw = key.astype(np.int64, copy=False)
            else:
                raw_list: list[int] = []
                for idx in key:
                    if isinstance(idx, bool) or not isinstance(idx, int):
                        raise TypeError(
                            "StateSpace sequence indices must contain only integers"
                        )
                    raw_list.append(idx)
                raw = np.asarray(raw_list, dtype=np.int64)
            normalized = np.where(raw < 0, raw + count, raw)
            if normalized.size and np.any((normalized < 0) | (normalized >= count)):
                raise IndexError("StateSpace index out of range")
            if int(np.unique(normalized).size) != int(normalized.size):
                raise ValueError("StateSpace sequence indices must be unique")
            left = block.left_idx[normalized]
            right = block.right_idx[normalized]
        else:
            raise TypeError(
                "StateSpace indices must be int, slice, range, or a sequence of ints, "
                f"not {type(key)}"
            )
        return MomentumBlockSpace.from_indexed_pairs(
            block.left_space, block.right_space, left, right
        )

    def __getstate__(self) -> dict[str, Any]:
        block = self.__dict__.get("_lazy")
        if isinstance(block, _LazyMomentumBlock):
            return {"_lazy": block}
        state = {
            key: value
            for key, value in self.__dict__.items()
            if key not in _CACHE_ATTRS and key != _MATERIALIZED_STRUCTURE
        }
        if _EAGER_STRUCTURE in state:
            state["structure"] = state.pop(_EAGER_STRUCTURE)
        state.pop("_lazy", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError(f"StateSpace state must be a dict, got {type(state)!r}.")
        if (
            "_lazy" in state
            and "structure" not in state
            and _EAGER_STRUCTURE not in state
        ):
            block = state["_lazy"]
            left = np.array(block.left_idx, dtype=np.int32, copy=True)
            right = np.array(block.right_idx, dtype=np.int32, copy=True)
            left.setflags(write=False)
            right.setflags(write=False)
            block = replace(block, left_idx=left, right_idx=right)
            object.__setattr__(
                self,
                "__dict__",
                {_EAGER_STRUCTURE: OrderedDict(), "_lazy": block},
            )
            return
        restored = {
            key: value
            for key, value in state.items()
            if key not in _CACHE_ATTRS and key != _MATERIALIZED_STRUCTURE
        }
        if "structure" in restored:
            restored[_EAGER_STRUCTURE] = restored.pop("structure")
        object.__setattr__(self, "__dict__", restored)

    def transposed(self) -> Self:
        """
        Return the same block space with every pair reversed.

        This maps each momentum label `(k1, k2)` to `(k2, k1)` while preserving
        the axis length and relative ordering of entries.
        """
        block = self.__dict__.get("_lazy")
        if isinstance(block, _LazyMomentumBlock):
            return cast(
                Self,
                MomentumBlockSpace.from_indexed_pairs(
                    block.right_space, block.left_space, block.right_idx, block.left_idx
                ),
            )
        return self.map(lambda p: (p[1], p[0]))

    def left(self) -> MomentumSpace:
        """
        Project block pairs onto their unique left momentum sectors.

        This reads the first component of each `(k1, k2)` label, removes
        duplicates, and returns the resulting
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] in
        first-seen order.

        Returns
        -------
        MomentumSpace
            Unique left-side momentum sectors appearing in this block space.

        Notes
        -----
        This is a deduplicating projection, not a lossless view of the block
        axis. If several pairs share the same left momentum, the returned space
        contains that momentum only once.
        """
        block = self.__dict__.get("_lazy")
        if isinstance(block, _LazyMomentumBlock):
            return _project_indexed_space(block.left_space, block.left_idx)
        return MomentumSpace(
            structure=restructure(
                OrderedDict((k_left, i) for i, (k_left, _) in enumerate(self))
            )
        )

    def right(self) -> MomentumSpace:
        """
        Project block pairs onto their unique right momentum sectors.

        This reads the second component of each `(k1, k2)` label, removes
        duplicates, and returns the resulting
        [`MomentumSpace`][qten.symbolics.state_space.MomentumSpace] in
        first-seen order.

        Returns
        -------
        MomentumSpace
            Unique right-side momentum sectors appearing in this block space.

        Notes
        -----
        This is a deduplicating projection, not a lossless view of the block
        axis. If several pairs share the same right momentum, the returned
        space contains that momentum only once.
        """
        block = self.__dict__.get("_lazy")
        if isinstance(block, _LazyMomentumBlock):
            return _project_indexed_space(block.right_space, block.right_idx)
        return MomentumSpace(
            structure=restructure(
                OrderedDict((k_right, i) for i, (_, k_right) in enumerate(self))
            )
        )


def _project_indexed_space(space: MomentumSpace, indices: np.ndarray) -> MomentumSpace:
    """First-seen unique momenta, still lazy when ``space`` is lazy."""
    if indices.size == 0:
        return cast(MomentumSpace, space[()])
    _unused, first = np.unique(indices, return_index=True)
    chosen = [int(indices[int(pos)]) for pos in np.sort(first)]
    return cast(MomentumSpace, space[chosen])


def _rows_from_momenta(
    momenta: Sequence[Momentum],
) -> tuple[ReciprocalLattice, np.ndarray, np.ndarray] | None:
    if not momenta:
        return None
    reciprocal = momenta[0].space
    if not isinstance(reciprocal, ReciprocalLattice):
        return None
    rows_p: list[list[int]] = []
    rows_q: list[list[int]] = []
    for momentum in momenta:
        if momentum.space != reciprocal:
            return None
        row_p: list[int] = []
        row_q: list[int] = []
        for axis in range(int(momentum.rep.rows)):
            parsed = _component_pq(momentum.rep[axis, 0])
            if parsed is None:
                return None
            row_p.append(parsed[0])
            row_q.append(parsed[1])
        rows_p.append(row_p)
        rows_q.append(row_q)
    reduced_p, reduced_q = _canonical_reduced_pq(rows_p, rows_q)
    return reciprocal, reduced_p, reduced_q


def _block_rational_hash(
    reduced: tuple[
        ReciprocalLattice,
        np.ndarray,
        np.ndarray,
        ReciprocalLattice,
        np.ndarray,
        np.ndarray,
    ],
) -> int:
    left_recip, left_p, left_q, right_recip, right_p, right_q = reduced
    return hash(
        (
            left_recip,
            right_recip,
            left_p.shape,
            left_p.tobytes(),
            left_q.tobytes(),
            right_p.shape,
            right_p.tobytes(),
            right_q.tobytes(),
        )
    )


def _block_rational_rows(
    space: "MomentumBlockSpace",
) -> (
    tuple[
        ReciprocalLattice,
        np.ndarray,
        np.ndarray,
        ReciprocalLattice,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    cached = space.__dict__.get(_CACHE_REDUCED)
    if cached is not None:
        return cached
    block = space.__dict__.get("_lazy")
    reduced = None
    if isinstance(block, _LazyMomentumBlock):
        left = _reduced_momentum_pq(block.left_space)
        right = _reduced_momentum_pq(block.right_space)
        if left is not None and right is not None:
            left_index = block.left_idx.astype(np.int64, copy=False)
            right_index = block.right_idx.astype(np.int64, copy=False)
            reduced = (
                left[0],
                np.ascontiguousarray(left[1][left_index]),
                np.ascontiguousarray(left[2][left_index]),
                right[0],
                np.ascontiguousarray(right[1][right_index]),
                np.ascontiguousarray(right[2][right_index]),
            )
    else:
        structure = space.__dict__.get(_EAGER_STRUCTURE)
        if isinstance(structure, OrderedDict) and structure:
            pairs = tuple(structure.keys())
            left_rows = _rows_from_momenta(tuple(pair[0] for pair in pairs))
            right_rows = _rows_from_momenta(tuple(pair[1] for pair in pairs))
            if left_rows is not None and right_rows is not None:
                reduced = (*left_rows, *right_rows)
    if reduced is not None:
        object.__setattr__(space, _CACHE_REDUCED, reduced)
    return reduced


def _momentum_block_equal(
    left: "MomentumBlockSpace", right: "MomentumBlockSpace"
) -> bool:
    if left is right:
        return True
    if left.dim != right.dim:
        return False
    if left.dim == 0:
        return True
    left_rows = _block_rational_rows(left)
    right_rows = _block_rational_rows(right)
    if left_rows is None or right_rows is None:
        if left_rows is None and right_rows is None:
            return left.structure == right.structure
        return False
    return all(
        left_rows[index] == right_rows[index]
        if index in (0, 3)
        else np.array_equal(left_rows[index], right_rows[index])
        for index in range(6)
    )


def _momentum_block_same_rays(
    left: "MomentumBlockSpace", right: "MomentumBlockSpace"
) -> bool:
    if left is right:
        return True
    if left.dim == 0 or right.dim == 0:
        return left.dim == right.dim
    left_rows = _block_rational_rows(left)
    right_rows = _block_rational_rows(right)
    if left_rows is None or right_rows is None:
        if left_rows is None and right_rows is None:
            return left.structure.keys() == right.structure.keys()
        return False
    if left_rows[0] != right_rows[0] or left_rows[3] != right_rows[3]:
        return False

    def _keys(rows: tuple) -> np.ndarray:
        packed = np.concatenate([rows[1], rows[2], rows[4], rows[5]], axis=1)
        return _unique_sorted_keys(_void_keys(packed))

    return np.array_equal(_keys(left_rows), _keys(right_rows))


def lazy_momentum_block(
    space: "MomentumBlockSpace",
) -> _LazyMomentumBlock | None:
    """Return the compact pair index, without materializing momenta."""
    block = space.__dict__.get("_lazy")
    if isinstance(block, _LazyMomentumBlock):
        return block
    return None


@dataclass(frozen=True)
class BzPath:
    """
    A Brillouin-zone path through high-symmetry waypoints.

    Attributes
    ----------
    k_space : MomentumSpace
        Unique momentum points sampled along the path.
    labels : tuple
        Labels for the waypoints in path order.
    waypoint_indices : tuple
        Indices into the dense path where each waypoint occurs.
    path_order : tuple
        For each dense path sample, index of the corresponding unique momentum
        in `k_space`.
    path_positions : tuple
        Cumulative Cartesian arc-length coordinate for each dense path sample.
    """

    k_space: MomentumSpace
    """
    Unique momentum points sampled along the path, with duplicates across
    segments removed while preserving the path's effective traversal order.
    """
    labels: tuple
    """
    Labels for the waypoints in path order, typically high-symmetry point
    names used for plotting.
    """
    waypoint_indices: tuple
    """
    Indices into the dense path where each waypoint occurs, suitable for axis
    ticks or segment markers in band-structure plots.
    """
    path_order: tuple
    """
    For each dense path sample, index of the corresponding unique momentum in
    `k_space`. This maps the full piecewise-linear path back onto the unique
    momentum list.
    """
    path_positions: tuple
    """
    Cumulative Cartesian arc-length coordinate for each dense path sample,
    used as the continuous x-axis parameter along the path.
    """


@Momentum.add_conversion(StateSpace)
def momentum_to_momentumspace(k: Momentum) -> StateSpace:
    """
    Convert one momentum point to a one-element momentum space.

    Parameters
    ----------
    k : Momentum
        Momentum point to wrap.

    Returns
    -------
    MomentumSpace
        One-element momentum space containing `k`.
    """
    structure = OrderedDict({k: 0})
    return MomentumSpace(structure=structure)


# Register the conversion from `Momentum` to `MomentumSpace`.
Momentum.add_conversion(MomentumSpace)(
    cast(Callable[[Momentum], MomentumSpace], momentum_to_momentumspace)
)


@StateSpace.extract.register
def _(space: MomentumSpace, _: type[ReciprocalLattice]) -> ReciprocalLattice:
    """
    Extract the unique reciprocal lattice shared by all momenta.

    Parameters
    ----------
    space : MomentumSpace
        Momentum space whose elements should share one reciprocal lattice.
    _ : type[ReciprocalLattice]
        Extraction target type.

    Returns
    -------
    ReciprocalLattice
        The unique reciprocal lattice used by every momentum in `space`.

    Raises
    ------
    ValueError
        If the space is empty or contains momenta from multiple reciprocal
        lattices.
    """
    cached = space.__dict__.get(_CACHE_RECIPROCAL)
    if cached is not None:
        return cached
    grid = space.__dict__.get("_lazy")
    if isinstance(grid, _LazyMomentumGrid):
        object.__setattr__(space, _CACHE_RECIPROCAL, grid.reciprocal)
        return grid.reciprocal
    if space.dim == 0:
        raise ValueError("MomentumSpace is empty")

    first = next(iter(space)).space
    if not all(k.space is first or k.space == first for k in space):
        raise ValueError("MomentumSpace does not have a unique ReciprocalLattice")
    object.__setattr__(space, _CACHE_RECIPROCAL, first)
    return first


@StateSpace.extract.register
def _(space: MomentumSpace, _: type[Lattice]) -> Lattice:
    """
    Extract the unique direct lattice dual to the shared reciprocal lattice.

    Parameters
    ----------
    space : MomentumSpace
        Momentum space whose elements should share one reciprocal lattice.
    _ : type[Lattice]
        Extraction target type.

    Returns
    -------
    Lattice
        The unique direct lattice dual to the reciprocal lattice used by every
        momentum in `space`.

    Raises
    ------
    ValueError
        If the space is empty or contains momenta from multiple reciprocal
        lattices.
    """
    return space.extract(ReciprocalLattice).dual


@lru_cache
def brillouin_zone(lattice: ReciprocalLattice) -> MomentumSpace:
    """
    Enumerate the discrete Brillouin-zone momenta of a reciprocal lattice.

    Parameters
    ----------
    lattice : ReciprocalLattice
        Reciprocal lattice whose Cartesian momentum samples should be
        collected.

    Returns
    -------
    MomentumSpace
        Momentum space whose ordering follows
        [`ReciprocalLattice.cartes()`][qten.geometries.spatials.ReciprocalLattice.cartes].
    """
    periods = _diagonal_periods(lattice)
    if periods is not None:
        axes = [np.arange(period, dtype=np.int32) for period in periods]
        grids = np.meshgrid(*axes, indexing="ij")
        numerators = np.column_stack([grid.ravel(order="C") for grid in grids])
        return MomentumSpace.from_rational_grid(lattice, numerators, periods)
    elements = lattice.cartes()
    structure = OrderedDict((el, n) for n, el in enumerate(elements))
    space = MomentumSpace(structure=structure)
    object.__setattr__(space, _CACHE_RECIPROCAL, lattice)
    return space


def _diagonal_periods(lattice: ReciprocalLattice) -> tuple[int, ...] | None:
    """Positive diagonal PBC periods, in ``cartes`` / meshgrid order."""
    return lattice.diagonal_periods


def _lazy_grid_of(space: "MomentumSpace") -> _LazyMomentumGrid | None:
    grid = space.__dict__.get("_lazy")
    if isinstance(grid, _LazyMomentumGrid):
        return grid
    return None


_MAX_I64_RATIONAL = 1 << 62


def _component_pq(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, sy.Rational):
        return None
    p, q = int(value.p), int(value.q)
    if abs(p) > _MAX_I64_RATIONAL or q <= 0 or q > _MAX_I64_RATIONAL:
        return None
    return p, q


def _eager_reduced_pq(
    space: "MomentumSpace",
) -> tuple[ReciprocalLattice, np.ndarray, np.ndarray] | None:
    structure = space.__dict__.get(_EAGER_STRUCTURE)
    if not isinstance(structure, OrderedDict) or len(structure) == 0:
        return None
    momenta = tuple(structure.keys())
    reciprocal = momenta[0].space
    if not isinstance(reciprocal, ReciprocalLattice):
        return None
    rows_p: list[list[int]] = []
    rows_q: list[list[int]] = []
    for momentum in momenta:
        if momentum.space != reciprocal:
            return None
        row_p: list[int] = []
        row_q: list[int] = []
        for axis in range(int(momentum.rep.rows)):
            parsed = _component_pq(momentum.rep[axis, 0])
            if parsed is None:
                return None
            row_p.append(parsed[0])
            row_q.append(parsed[1])
        rows_p.append(row_p)
        rows_q.append(row_q)
    reduced_p, reduced_q = _exact_reduced_pq(rows_p, rows_q)
    return reciprocal, reduced_p, reduced_q


def _reduced_momentum_pq(
    space: "MomentumSpace",
) -> tuple[ReciprocalLattice, np.ndarray, np.ndarray] | None:
    cached = space.__dict__.get(_CACHE_REDUCED)
    if cached is not None:
        return cached
    grid = _lazy_grid_of(space)
    if grid is not None:
        reduced_p, reduced_q = _canonical_reduced_pq(grid.numerators, grid.denoms)
        reduced = (grid.reciprocal, reduced_p, reduced_q)
    else:
        reduced = _eager_reduced_pq(space)
    if reduced is not None:
        object.__setattr__(space, _CACHE_REDUCED, reduced)
    return reduced


def _momentum_spaces_equal(left: "MomentumSpace", right: "MomentumSpace") -> bool:
    if left is right:
        return True
    if left.dim != right.dim:
        return False
    if left.dim == 0:
        return True
    left_reduced = _reduced_momentum_pq(left)
    right_reduced = _reduced_momentum_pq(right)
    if left_reduced is None or right_reduced is None:
        if left_reduced is None and right_reduced is None:
            return left.structure == right.structure
        return False
    return (
        left_reduced[0] == right_reduced[0]
        and np.array_equal(left_reduced[1], right_reduced[1])
        and np.array_equal(left_reduced[2], right_reduced[2])
    )


def _unique_sorted_keys(keys: np.ndarray) -> np.ndarray:
    if keys.shape[0] == 0:
        return keys
    ordered = np.sort(keys)
    change = np.empty(ordered.shape[0], dtype=bool)
    change[0] = True
    if ordered.shape[0] > 1:
        change[1:] = ordered[1:] != ordered[:-1]
    return ordered[change]


def _momentum_same_rays(left: "MomentumSpace", right: "MomentumSpace") -> bool:
    if left is right:
        return True
    if left.dim != right.dim:
        return False
    if left.dim == 0:
        return True
    left_reduced = _reduced_momentum_pq(left)
    right_reduced = _reduced_momentum_pq(right)
    if left_reduced is None or right_reduced is None:
        if left_reduced is None and right_reduced is None:
            return left.structure.keys() == right.structure.keys()
        return False
    if left_reduced[0] != right_reduced[0]:
        return False
    left_keys = _unique_sorted_keys(
        _void_keys(np.concatenate([left_reduced[1], left_reduced[2]], axis=1))
    )
    right_keys = _unique_sorted_keys(
        _void_keys(np.concatenate([right_reduced[1], right_reduced[2]], axis=1))
    )
    if left_keys.shape[0] != left.dim or right_keys.shape[0] != right.dim:
        return False
    return np.array_equal(left_keys, right_keys)


def _search_index_order(
    src_p: np.ndarray,
    src_q: np.ndarray,
    dest_p: np.ndarray,
    dest_q: np.ndarray,
    *,
    missing: str,
) -> Tuple[int, ...]:
    src_keys = _void_keys(np.concatenate([src_p, src_q], axis=1))
    dest_keys = _void_keys(np.concatenate([dest_p, dest_q], axis=1))
    order = np.argsort(src_keys, kind="mergesort")
    sorted_keys = src_keys[order]
    position = np.searchsorted(sorted_keys, dest_keys)
    absent = sorted_keys.shape[0] == 0 or np.any(position >= sorted_keys.shape[0])
    if not absent:
        absent = bool(np.any(sorted_keys[position] != dest_keys))
    if absent:
        raise ValueError(missing)
    return tuple(int(index) for index in order[position])


def _lazy_index_order(src: "StateSpace", dest: "StateSpace") -> Tuple[int, ...] | None:
    if not isinstance(src, MomentumSpace) or not isinstance(dest, MomentumSpace):
        return None
    if dest.dim == 0:
        return ()
    src_reduced = _reduced_momentum_pq(src)
    dest_reduced = _reduced_momentum_pq(dest)
    if src_reduced is None or dest_reduced is None or src_reduced[0] != dest_reduced[0]:
        return None
    missing = "Cannot build permutation order: destination contains keys not present in source."
    return _search_index_order(
        src_reduced[1],
        src_reduced[2],
        dest_reduced[1],
        dest_reduced[2],
        missing=missing,
    )


def _normalized_numerators(grid: _LazyMomentumGrid) -> np.ndarray:
    denoms = np.asarray(grid.denoms, dtype=np.int64)
    return np.ascontiguousarray(
        np.mod(np.asarray(grid.numerators, dtype=np.int64), denoms)
    )


def _scale_numerators(
    numerators: np.ndarray, denoms: tuple[int, ...], common: tuple[int, ...]
) -> np.ndarray:
    factor = [common[axis] // denoms[axis] for axis in range(len(common))]
    return numerators * np.asarray(factor, dtype=np.int64)


def _aligned_block_indices(
    block: _LazyMomentumBlock,
    left_space: "MomentumSpace",
    right_space: "MomentumSpace",
) -> tuple[np.ndarray, np.ndarray] | None:
    """Indices of ``block`` pairs inside ``left_space`` and ``right_space``."""

    def _map(
        index: np.ndarray, source: "MomentumSpace", target: "MomentumSpace"
    ) -> np.ndarray | None:
        values = np.asarray(index, dtype=np.int64)
        if source is target:
            return values
        mapping = _lazy_index_order(target, source)
        if mapping is None:
            return None
        return np.asarray(mapping, dtype=np.int64)[values]

    left_idx = _map(block.left_idx, block.left_space, left_space)
    right_idx = _map(block.right_idx, block.right_space, right_space)
    if left_idx is None or right_idx is None:
        return None
    return left_idx, right_idx


def _pair_index_keys(left_idx: np.ndarray, right_idx: np.ndarray) -> np.ndarray:
    if left_idx.size == 0:
        stacked = np.zeros((0, 2), dtype=np.int64)
    else:
        stacked = np.stack(
            [
                np.asarray(left_idx, dtype=np.int64),
                np.asarray(right_idx, dtype=np.int64),
            ],
            axis=1,
        )
    return _void_keys(stacked)


def _lazy_block_combine(
    left: "StateSpace", right: "StateSpace", operation: str
) -> "MomentumBlockSpace | None":
    """Union, difference, or intersection of two lazy momentum-block spaces."""
    if not isinstance(left, MomentumBlockSpace) or not isinstance(
        right, MomentumBlockSpace
    ):
        return None
    left_block = lazy_momentum_block(left)
    right_block = lazy_momentum_block(right)
    if left_block is None or right_block is None:
        return None
    aligned = _aligned_block_indices(
        right_block, left_block.left_space, left_block.right_space
    )
    if aligned is None:
        return None
    right_left_idx, right_right_idx = aligned
    left_left_idx = np.asarray(left_block.left_idx, dtype=np.int64)
    left_right_idx = np.asarray(left_block.right_idx, dtype=np.int64)
    left_keys = _pair_index_keys(left_left_idx, left_right_idx)
    right_keys = _pair_index_keys(right_left_idx, right_right_idx)
    sorted_left = np.sort(left_keys)
    sorted_right = np.sort(right_keys)
    if operation == "add":
        fresh = ~_keys_found(sorted_left, right_keys)
        if not np.any(fresh):
            return left
        out_left = np.concatenate([left_left_idx, right_left_idx[fresh]])
        out_right = np.concatenate([left_right_idx, right_right_idx[fresh]])
    elif operation == "sub":
        keep = ~_keys_found(sorted_right, left_keys)
        out_left = left_left_idx[keep]
        out_right = left_right_idx[keep]
    elif operation == "and":
        keep = _keys_found(sorted_right, left_keys)
        out_left = left_left_idx[keep]
        out_right = left_right_idx[keep]
    else:
        raise ValueError(f"Unknown momentum-block combine operation {operation!r}.")
    return MomentumBlockSpace.from_indexed_pairs(
        left_block.left_space, left_block.right_space, out_left, out_right
    )


def _lazy_block_index_order(
    src: "StateSpace", dest: "StateSpace"
) -> Tuple[int, ...] | None:
    """Index in ``src`` of every pair in ``dest``, without building momenta."""
    if not isinstance(src, MomentumBlockSpace) or not isinstance(
        dest, MomentumBlockSpace
    ):
        return None
    if dest.dim == 0:
        return ()
    src_block = lazy_momentum_block(src)
    dest_block = lazy_momentum_block(dest)
    if src_block is None or dest_block is None:
        return None
    aligned = _aligned_block_indices(
        dest_block, src_block.left_space, src_block.right_space
    )
    if aligned is None:
        return None
    src_keys = _pair_index_keys(
        np.asarray(src_block.left_idx, dtype=np.int64),
        np.asarray(src_block.right_idx, dtype=np.int64),
    )
    dest_keys = _pair_index_keys(*aligned)
    order = np.argsort(src_keys, kind="mergesort")
    sorted_keys = src_keys[order]
    position = np.searchsorted(sorted_keys, dest_keys)
    absent = sorted_keys.shape[0] == 0 or np.any(position >= sorted_keys.shape[0])
    if not absent:
        absent = bool(np.any(sorted_keys[position] != dest_keys))
    if absent:
        raise ValueError(
            "Cannot build permutation order: destination contains keys not present in source."
        )
    return tuple(int(index) for index in order[position])


def _lazy_momentum_combine(
    left: "StateSpace", right: "StateSpace", operation: str
) -> "MomentumSpace | None":
    if not isinstance(left, MomentumSpace) or not isinstance(right, MomentumSpace):
        return None
    left_grid = _lazy_grid_of(left)
    right_grid = _lazy_grid_of(right)
    if (
        left_grid is None
        or right_grid is None
        or left_grid.reciprocal != right_grid.reciprocal
        or len(left_grid.denoms) != len(right_grid.denoms)
    ):
        return None
    common = tuple(
        math.lcm(int(left_denom), int(right_denom))
        for left_denom, right_denom in zip(left_grid.denoms, right_grid.denoms)
    )
    if any(denom > _MAX_I64_RATIONAL for denom in common):
        return None
    left_nums = _scale_numerators(
        _normalized_numerators(left_grid), left_grid.denoms, common
    )
    right_nums = _scale_numerators(
        _normalized_numerators(right_grid), right_grid.denoms, common
    )
    left_keys = _void_keys(left_nums)
    right_keys = _void_keys(right_nums)
    left_rows = left_nums[_first_indices(left_keys)]
    right_rows = right_nums[_first_indices(right_keys)]
    sorted_left = np.sort(left_keys[_first_indices(left_keys)])
    sorted_right = np.sort(right_keys[_first_indices(right_keys)])
    if operation == "add":
        selected = np.concatenate(
            [left_rows, right_rows[~_keys_found(sorted_left, _void_keys(right_rows))]],
            axis=0,
        )
    elif operation == "sub":
        selected = left_rows[~_keys_found(sorted_right, _void_keys(left_rows))]
    elif operation == "and":
        selected = left_rows[_keys_found(sorted_right, _void_keys(left_rows))]
    else:
        raise ValueError(f"Unknown momentum combine operation {operation!r}.")
    if selected.size == 0:
        selected = np.zeros((0, len(common)), dtype=np.int64)
    return MomentumSpace.from_rational_grid(left_grid.reciprocal, selected, common)


@dataclass(frozen=True)
class _BAxis:
    pass


@need_validation()
@dataclass(frozen=True, eq=False)
class BroadcastSpace(StateSpace[_BAxis]):
    """
    Metadata marker for singleton/broadcast tensor axes.

    Design intent
    -------------
    [`BroadcastSpace`][qten.symbolics.state_space.BroadcastSpace] represents an axis that behaves like a size-1 axis under
    tensor broadcasting. It is used to model dimensions introduced by
    `unsqueeze`, `None` indexing, or other operations where data may be
    expanded without introducing a concrete physical basis.

    Structure semantics
    -------------------
    [`BroadcastSpace`][qten.symbolics.state_space.BroadcastSpace] stores a private singleton marker in `structure`:
    `OrderedDict({_BAxis(): 0})`.
    This keeps the axis dimension at `1` while still providing a stable
    coordinate for structure-based index mapping helpers.

    Implication for index mapping
    -----------------------------
    For `BroadcastSpace -> BroadcastSpace`, [`embedding_order(...)`][qten.symbolics.state_space.embedding_order] resolves to
    `(0,)`. This is intentional and allows consumers that build runtime index
    coordinates from structure mappings to treat broadcast axes as a singleton
    axis at position `0`.

    The `_BAxis` marker is internal implementation detail. It is not a physical
    basis element and should not be relied on outside broadcast-axis plumbing.

    Compatibility rules
    -------------------
    Multimethod rules in this module treat [`BroadcastSpace`][qten.symbolics.state_space.BroadcastSpace] as compatible
    with any [`StateSpace`][qten.symbolics.state_space.StateSpace] in [`same_rays(...)`][qten.symbolics.state_space.same_rays], and as neutral in
    `__add__(...)`. The neutral-addition behavior is `BroadcastSpace + X -> X`,
    `X + BroadcastSpace -> X`, and
    `BroadcastSpace + BroadcastSpace -> BroadcastSpace`.

    This makes it suitable as a placeholder axis that can be promoted to a
    concrete state space during alignment/broadcast operations.

    Attributes
    ----------
    structure : OrderedDict
        Private singleton mapping `OrderedDict({_BAxis(): 0})` used to encode a
        size-1 broadcast axis.
    """

    # Internal singleton marker so structure-based mappings can emit index 0.
    structure: OrderedDict = field(
        default_factory=lambda: OrderedDict({_BAxis(): 0}), init=False
    )
    """
    Private singleton mapping `OrderedDict({_BAxis(): 0})` used to encode a
    size-1 broadcast axis. The stored marker is internal and exists only so
    structure-based helpers can consistently refer to the unique broadcast slot.
    """

    def __hash__(self) -> int:
        """
        Return a hash for the singleton broadcast-axis structure.

        [`BroadcastSpace`][qten.symbolics.state_space.BroadcastSpace] hashes the
        same ordered structure snapshot as
        [`StateSpace`][qten.symbolics.state_space.StateSpace]. Because the
        structure always contains one private `_BAxis` marker at index `0`, the
        hash represents this singleton broadcast dimension rather than a
        physical basis element.

        Returns
        -------
        int
            Hash value for the ordered singleton `(_BAxis(), 0)` mapping.
        """
        return StateSpace.__hash__(self)

    def __repr__(self):
        """
        Return the broadcast-axis marker representation.

        Returns
        -------
        str
            The literal string `"BroadcastSpace"`.
        """
        return "BroadcastSpace"

    __str__ = __repr__


@same_rays.register
def _(a: BroadcastSpace, b: BroadcastSpace) -> bool:
    return True


@same_rays.register
def _(a: StateSpace, b: BroadcastSpace) -> bool:
    return True


@same_rays.register
def _(a: BroadcastSpace, b: StateSpace) -> bool:
    return True


# The set union of any StateSpace with a BroadcastSpace is a BroadcastSpace
@Operable.__add__.register
def _(a: BroadcastSpace, b: BroadcastSpace):
    return BroadcastSpace()


@Operable.__add__.register
def _(a: StateSpace, b: BroadcastSpace):
    return a


@Operable.__add__.register
def _(a: BroadcastSpace, b: StateSpace):
    return b


@need_validation()
@dataclass(frozen=True, eq=False)
class IndexSpace(StateSpace[int]):
    """
    A simple state space where the spatial elements are just integer indices.
    This can be useful for representing generic tensor dimensions that don't
    have a specific physical interpretation, such as the virtual bond dimension in a TNS.
    """

    def __hash__(self) -> int:
        """
        Return a hash derived from the ordered integer-index structure.

        [`IndexSpace`][qten.symbolics.state_space.IndexSpace] uses the same
        structure-based hash as
        [`StateSpace`][qten.symbolics.state_space.StateSpace]. The hash includes
        each integer element and its stored basis index in order. For spaces
        produced by [`linear(size)`][qten.symbolics.state_space.IndexSpace.linear],
        this is the hash of the canonical mapping `0 -> 0`, `1 -> 1`, and so on.

        Returns
        -------
        int
            Hash value for the ordered `(int, index)` mapping.
        """
        return StateSpace.__hash__(self)

    @staticmethod
    def linear(size: int) -> "IndexSpace":
        """
        Build a contiguous index space of length [`size`][qten.geometries.spatials.ReciprocalLattice.size].

        The resulting space contains integer keys `0..size-1`, each mapped to
        the same integer index.

        Parameters
        ----------
        size : int
            Number of indices in the space.

        Returns
        -------
        IndexSpace
            A contiguous [`IndexSpace`][qten.symbolics.state_space.IndexSpace] with canonical linear ordering.

        Raises
        ------
        ValueError
            If [`size`][qten.geometries.spatials.ReciprocalLattice.size] is negative.
        """
        if size < 0:
            raise ValueError("IndexSpace size must be non-negative.")
        return IndexSpace(OrderedDict((i, i) for i in range(size)))

    def __str__(self):
        """
        Return a compact index-space summary.

        Returns
        -------
        str
            Summary containing the index-space size.
        """
        return f"IndexSpace(size={self.dim})"

    def __repr__(self):
        """
        Return the developer representation of this index space.

        Returns
        -------
        str
            Same value as `str(self)`.
        """
        return str(self)


class StateSpaceFactorization(NamedTuple):
    """
    Ruleset for factorizing one [`StateSpace`][qten.symbolics.state_space.StateSpace]-like tensor dimension.

    Attributes
    ----------
    factorized : Tuple[StateSpace, ...]
        Target factor spaces in `torch.Tensor.reshape` ordering.
    align_dim : StateSpace
        A permutation of the original dimension whose flattened order is
        compatible with reshaping into `factorized`.
    """

    factorized: Tuple[StateSpace, ...]
    align_dim: StateSpace
