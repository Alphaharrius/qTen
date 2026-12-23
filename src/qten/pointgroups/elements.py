r"""
Symbolic point-group element representations.

This module defines the core single-element objects used by QTen's symmetry
machinery. [`PointGroupElement`][qten.pointgroups.elements.PointGroupElement]
stores an exact linear representation (`irrep` on the model, optional
`rotation3` in \(O(3)\), and a construction-time `spin` policy), derives
Euclidean polynomial bases, and computes symbolic eigen-basis sectors.
[`PointGroupOpr`][qten.pointgroups.elements.PointGroupOpr] couples that linear
action with an affine offset. Polynomial sector labels live in
[`PointGroupBasis`][qten.pointgroups.basis.PointGroupBasis].

Repository usage
----------------
Use this module for explicit point-group construction and algebra. Higher-level
query-string construction is available through
[`pointgroup()`][qten.pointgroups.pointgroup], multi-generator
groups live in [`qten.pointgroups.finite`][qten.pointgroups.finite], and
tensor/Hilbert-space projection helpers live in
[`qten.pointgroups.ops`][qten.pointgroups.ops].
"""

from dataclasses import dataclass
from typing import Dict, NoReturn, Tuple, cast
from collections import OrderedDict
from itertools import product
from functools import lru_cache, reduce
import sympy as sy

from ..abstracts import HasBase, Operable
from ..geometries import AffineSpace, Momentum, Offset
from ..phys._spin_types import Spin, as_spin
from ..symbolics import Opr, U1Basis
from ..validations import need_validation
from ..validations.symbolics import check_invertibility, check_numerical
from ..utils.collections_ext import FrozenDict
from ..symbolics import Multiple
from .basis import PointGroupBasis


def _require_unique_axes(axes: Tuple[sy.Symbol, ...], *, role: str) -> None:
    if len(set(axes)) != len(axes):
        raise ValueError(
            f"PointGroupElement {role} axes must be unique for composition, got {axes}."
        )


def _merged_axes(
    left_axes: Tuple[sy.Symbol, ...], right_axes: Tuple[sy.Symbol, ...]
) -> Tuple[sy.Symbol, ...]:
    """
    Build the canonical merged axis order for composing two groups.

    The merge preserves the full left-axis order and then appends only those
    right axes that are not already present.
    """
    return left_axes + tuple(axis for axis in right_axes if axis not in left_axes)


def _embed_irrep_to_axes(
    irrep: sy.ImmutableDenseMatrix,
    src_axes: Tuple[sy.Symbol, ...],
    dst_axes: Tuple[sy.Symbol, ...],
) -> sy.ImmutableDenseMatrix:
    """
    Embed an operator into a larger/reordered axis basis.

    Axes present in `src_axes` are mapped into `dst_axes` by symbol identity.
    Any axis present in `dst_axes` but absent in `src_axes` is treated as an
    untouched coordinate and therefore carries the identity action.
    """
    axis_to_dst = {axis: i for i, axis in enumerate(dst_axes)}
    embedded = sy.ImmutableDenseMatrix.eye(len(dst_axes))
    data = sy.Matrix(embedded)
    for i, row_axis in enumerate(src_axes):
        for j, col_axis in enumerate(src_axes):
            data[axis_to_dst[row_axis], axis_to_dst[col_axis]] = irrep[i, j]
    return sy.ImmutableDenseMatrix(sy.simplify(data))


@need_validation(check_invertibility("irrep"), check_numerical("irrep"))
@dataclass(frozen=True)
class PointGroupElement(Opr):
    r"""
    Linear point operation represented on Cartesian coordinate functions.

    [`PointGroupElement`][qten.pointgroups.elements.PointGroupElement] stores the linear part `g` of a symmetry/operator as an
    exact matrix `irrep` acting on the coordinate axes `axes`. It provides the
    order-dependent polynomial representations induced by that linear action
    and the corresponding eigen-basis functions ([`PointGroupBasis`][qten.pointgroups.basis.PointGroupBasis]).
    A single element may belong to an abelian or a non-abelian group.

    Mathematical meaning
    --------------------
    Let the coordinate vector be \(x = (x_1, \ldots, x_d)^{\mathsf{T}}\).
    The matrix `irrep` defines a linear action \(x \mapsto Gx\), where \(G\)
    is the stored `irrep` matrix.

    From this degree-1 action, the class constructs higher-order polynomial
    representations on homogeneous monomials of total degree `order`. For
    example:

    For `order = 0`, the representation acts on constant functions and is
    always the trivial `1x1` representation `[1]`. For `order = 1`, the
    representation is the original Euclidean representation `irrep`. For
    `order = 2`, the representation acts on quadratic monomials such as `x^2`,
    `xy`, and `y^2`.

    Because coordinate symbols commute, the raw tensor-product representation is
    symmetrized onto the commuting monomial basis. The resulting matrix is
    returned by [`euclidean_repr(order)`][qten.pointgroups.elements.PointGroupElement.euclidean_repr].

    For a homogeneous monomial basis \(\phi_m(x)\), the derived representation
    acts by rewriting \(\phi_m(Gx)\) back in the commuting monomial basis.

    Parameters
    ----------
    irrep : sy.ImmutableDenseMatrix
        Exact linear representation matrix of the operator in the coordinate
        basis defined by `axes`.
    axes : Tuple[sy.Symbol, ...]
        Ordered coordinate symbols on which `irrep` acts.
    rotation3 : sy.ImmutableDenseMatrix | None, optional
        The same physical operation as a Cartesian \(O(3)\) matrix, used to lift
        spin-1/2. Three-dimensional groups may leave this unset and use
        `irrep`. Lower-dimensional groups must set it at construction.
    spin : str, default `"electron"`
        Construction-time spin policy. `"electron"` lifts `rotation3`;
        `"trivial"` uses \(u(g)=I\).

    Attributes
    ----------
    irrep : sy.ImmutableDenseMatrix
        Exact linear representation matrix of the operator in the coordinate
        basis defined by `axes`.
    axes : Tuple[sy.Symbol, ...]
        Ordered coordinate symbols on which `irrep` acts.
    rotation3 : sy.ImmutableDenseMatrix | None
        Stored 3D rotation used for the \(SU(2)\) lift, or `None` when `irrep`
        is already that 3D matrix.
    spin : str
        `"electron"` or `"trivial"`, fixed at construction.

    Main API
    --------
    [`euclidean_repr(order)`][qten.pointgroups.elements.PointGroupElement.euclidean_repr]
    returns the symmetrized linear action on homogeneous commuting monomials of
    degree `order`. [`basis(order)`][qten.pointgroups.elements.PointGroupElement.basis]
    returns eigen-basis functions of that representation as
    [`PointGroupBasis`][qten.pointgroups.basis.PointGroupBasis] objects keyed by
    eigenvalue. [`basis_table`][qten.pointgroups.elements.PointGroupElement.basis_table]
    collects representative eigen-basis functions across increasing polynomial
    orders until all characters of the finite represented element are found.
    [`group_order(max_order=128)`][qten.pointgroups.elements.PointGroupElement.group_order]
    returns the smallest positive integer `n` such that `irrep**n = I`.

    Notes
    -----
    [`PointGroupElement`][qten.pointgroups.elements.PointGroupElement] is the linear object. To obtain an affine operator of the
    form \(x \mapsto gx + t\), wrap it in [`PointGroupOpr`][qten.pointgroups.elements.PointGroupOpr]. In that sense, [`PointGroupOpr`][qten.pointgroups.elements.PointGroupOpr]
    is the affine extension of [`PointGroupElement`][qten.pointgroups.elements.PointGroupElement].

    `PointGroupElement @ PointGroupElement` composes linear maps in the same algebraic
    order as every other [`Opr`][qten.symbolics.hilbert_space.Opr]: `(a @ b) @ x == a(b(x))`. When the two groups
    use different but compatible ordered axis tuples, composition first embeds
    both matrices into a common axis basis. The merged basis preserves the full
    left-axis order and appends only unseen right axes. Missing axes act by the
    identity, while shared axes are aligned by symbol and reordered as needed.
    Both operands must share the same `spin` policy, and either both store
    `rotation3` or neither does.

    The [`group_order()`][qten.pointgroups.elements.PointGroupElement.group_order] and [`basis_table`][qten.pointgroups.elements.PointGroupElement.basis_table] utilities assume the represented
    element has finite order. They apply to a single finite-order operation,
    not only to abelian groups, and may fail or be incomplete for
    infinite-order linear maps.
    """

    irrep: sy.ImmutableDenseMatrix
    """
    Exact linear representation matrix of the operator in the coordinate
    basis defined by `axes`. This is the degree-1 action from which higher
    polynomial representations are constructed.
    """
    axes: Tuple[sy.Symbol, ...]
    """
    Ordered coordinate symbols on which `irrep` acts. Their order fixes the
    ambient coordinate basis for all derived polynomial representations.
    """
    rotation3: sy.ImmutableDenseMatrix | None = None
    r"""
    The same physical operation as a Cartesian \(O(3)\) matrix, used to lift
    spin-1/2. Three-dimensional groups may leave this unset and use `irrep`.
    Lower-dimensional groups must set it at construction; it is not inferred
    by padding `irrep` at lift time.
    """
    spin: str = "electron"
    r"""
    Spin policy fixed at construction. ``"electron"`` uses the \(SU(2)\) lift of
    `rotation3`. ``"trivial"`` uses \(u(g)=I\).
    """

    def with_irrep(
        self,
        irrep: sy.ImmutableDenseMatrix,
        axes: Tuple[sy.Symbol, ...] | None = None,
        *,
        rotation3: sy.ImmutableDenseMatrix | None | object = ...,
    ) -> "PointGroupElement":
        """Return a copy with a new spatial matrix, keeping spin metadata."""
        return PointGroupElement(
            irrep=irrep,
            axes=self.axes if axes is None else axes,
            rotation3=self.rotation3 if rotation3 is ... else rotation3,
            spin=self.spin,
        )

    @lru_cache
    def _full_indices(self, order: int):
        """
        Enumerate all ordered monomial indices for the tensor-product basis.

        Returns
        -------
        Tuple[Tuple[sy.Symbol, ...], ...]
            Cartesian product of `axes` repeated `order` times.
            Each inner tuple represents one ordered monomial index before
            commutative contraction.
        """
        if order == 0:
            return ((),)
        return tuple(product(*((self.axes,) * order)))

    @lru_cache
    def _commute_indices(self, order: int):
        """
        Build canonical monomial indices under symbol commutation.

        Returns
        -------
        Tuple[Tuple[sy.Symbol, ...], ...]
            Ordered subset of `_full_indices(order)` where permutations that differ
            only by factor ordering are collapsed to a single representative.
        """
        indices = self._full_indices(order)
        _, select_rules = PointGroupElement._get_contract_select_rules(indices)
        sorted_rules = sorted(select_rules, key=lambda x: x[1])
        return tuple(indices[n] for n, _ in sorted_rules)

    @lru_cache
    def euclidean_basis(self, order: int) -> sy.ImmutableDenseMatrix:
        """
        Return commuting Euclidean monomials spanning the polynomial basis.

        Parameters
        ----------
        order : int
            Homogeneous polynomial degree. `order=0` returns the constant
            monomial basis.

        Returns
        -------
        sy.ImmutableDenseMatrix
            Row matrix whose entries are monomials formed from canonical
            commuting indices of degree `order`.
        """
        indices = self._commute_indices(order)
        return sy.ImmutableDenseMatrix([sy.prod(idx) for idx in indices]).T

    @staticmethod
    @lru_cache
    def _get_contract_select_rules(indices: Tuple[Tuple[sy.Symbol, ...], ...]):
        """
            Compute contraction and selection rules for commutative symmetrization.

        Returned maps
        -------------
        Contract rules map each full tensor-product index position to a
        commutative monomial class. Select rules pick one representative full index
        position for each commutative monomial class.

            Parameters
            ----------
            indices : Tuple[Tuple[sy.Symbol, ...], ...]
                Full ordered tensor-product indices.

            Returns
            -------
            Tuple[list[Tuple[int, int]], list[Tuple[int, int]]]
                Pair `(contract_rules, select_rules)` used to contract the raw
                tensor-product representation onto commuting monomials.
        """
        commute_index_table: OrderedDict[Tuple[sy.Symbol, ...], int] = OrderedDict()
        contract_indices = []
        select_indices = []
        order_indices = set()
        order_idx = 0
        for n, idx in enumerate(indices):
            key = tuple(sorted(idx, key=lambda s: s.name))
            m = commute_index_table.setdefault(key, order_idx)

            contract_indices.append((n, m))
            if m not in order_indices:
                select_indices.append((n, m))
                order_indices.add(m)
                order_idx += 1

        return contract_indices, select_indices

    @lru_cache
    def _raw_euclidean_repr(self, order: int) -> sy.ImmutableDenseMatrix:
        """
        Representation on the raw ordered tensor-product monomial basis.

        Returns
        -------
        sy.ImmutableDenseMatrix | sy.MatrixBase
            Kronecker power `irrep ⊗ ... ⊗ irrep` with `order` factors.
        """
        if order == 0:
            return sy.ImmutableDenseMatrix([[1]])
        return reduce(sy.kronecker_product, (self.irrep,) * order)

    @lru_cache
    def euclidean_repr(self, order: int) -> sy.ImmutableDenseMatrix:
        """
        Symmetrized representation on the commuting polynomial basis.

        Parameters
        ----------
        order : int
            Homogeneous polynomial degree for the induced representation.
            `order=0` returns the trivial one-dimensional representation.

        Returns
        -------
        sy.ImmutableDenseMatrix
            Matrix representation after contracting permutation-equivalent
            tensor-product monomials and selecting canonical representatives.
        """
        indices = self._full_indices(order)
        contract_indices, select_indices = self._get_contract_select_rules(indices)

        contract_matrix = sy.zeros(len(indices), len(select_indices))
        for i, j in contract_indices:
            contract_matrix[i, j] = 1

        select_matrix = sy.zeros(len(indices), len(select_indices))
        for i, j in select_indices:
            select_matrix[i, j] = 1

        return select_matrix.T @ self._raw_euclidean_repr(order) @ contract_matrix

    @lru_cache
    def group_order(self, max_order: int = 128) -> int:
        r"""
        Return the order of this represented group element.

        The order is the smallest positive integer `n` such that \(G^n = I\)
        and (when ``rotation3`` is set) \(R_3^n = I_3\).
        """
        ident = sy.ImmutableDenseMatrix.eye(self.irrep.rows)
        power = ident
        rot3_ident = (
            sy.ImmutableDenseMatrix.eye(3) if self.rotation3 is not None else None
        )
        rot3_power = rot3_ident
        for n in range(1, max_order + 1):
            power = sy.ImmutableDenseMatrix(sy.simplify(power @ self.irrep))
            if self.rotation3 is not None and rot3_power is not None:
                rot3_power = sy.ImmutableDenseMatrix(
                    sy.simplify(rot3_power @ self.rotation3)
                )
                if power.equals(ident) and rot3_power.equals(rot3_ident):
                    return n
            elif power.equals(ident):
                return n
        raise ValueError(
            f"Failed to determine a finite group order within max_order={max_order} "
            f"for irrep={self.irrep!r}."
        )

    @lru_cache
    def inv(self) -> "PointGroupElement":
        """
        Return the inverse linear operator in the same ordered axis basis.

        The inverse is computed exactly from `irrep.inv()` and keeps the same
        `axes`, so `self @ self.inv()` and `self.inv() @ self` both represent
        the identity map on that coordinate system.
        """
        rotation3 = None
        if self.rotation3 is not None:
            rotation3 = sy.ImmutableDenseMatrix(sy.simplify(self.rotation3.inv()))
        return self.with_irrep(
            sy.ImmutableDenseMatrix(sy.simplify(self.irrep.inv())),
            rotation3=rotation3,
        )

    @lru_cache
    def basis(self, order: int) -> FrozenDict:
        """
        Compute abelian eigen-basis functions from [`euclidean_repr(order)`][qten.pointgroups.elements.PointGroupElement.euclidean_repr] eigenvectors.

        Parameters
        ----------
        order : int
            Homogeneous polynomial degree used to build the Euclidean
            representation before diagonalization.

        Returns
        -------
        FrozenDict
            Mapping from eigenvalue to normalized [`PointGroupBasis`][qten.pointgroups.basis.PointGroupBasis] eigenfunction.
            Normalization is fixed by dividing by the first non-zero coefficient
            in each eigenvector.
        """
        transform = self.euclidean_repr(order)
        eig = transform.eigenvects()

        tbl = {}
        for v, _, vec_group in eig:
            vec = vec_group[0]
            tbl[v] = PointGroupBasis.from_rep(
                rep=sy.ImmutableDenseMatrix(vec),
                euclidean_basis=self.euclidean_basis(order),
                axes=self.axes,
                order=order,
                irrep=sy.simplify(v),
            )

        return FrozenDict(tbl)

    @property
    @lru_cache
    def basis_table(self) -> FrozenDict:
        """
        Build a complete eigen-basis lookup table across polynomial orders.

        The table is accumulated by increasing homogeneous order, starting from
        `0`, until enough eigen-basis functions have been found to cover the
        full finite group order returned by
        [`group_order`][qten.pointgroups.elements.PointGroupElement.group_order].

        Returns
        -------
        FrozenDict
            Mapping from eigenvalue/character to a representative
            [`PointGroupBasis`][qten.pointgroups.basis.PointGroupBasis].

        Raises
        ------
        ValueError
            If no complete table is found up to order `group_order() - 1`.
        """
        g_order = self.group_order()
        tbl: Dict[sy.Expr, PointGroupBasis] = {}
        for order in range(g_order):
            tbl = {**self.basis(order), **tbl}
            if len(tbl) == g_order:
                return FrozenDict(tbl)
        raise ValueError(
            f"Failed to build a complete basis table up to order {g_order - 1}."
        )


@Operable.__matmul__.register
def _(left: PointGroupElement, right: PointGroupElement) -> PointGroupElement:
    """
    Compose two linear point operations in algebraic `@` order.

    The returned element represents the map `left(right(x))`. Both
    operands must share the same `spin` policy. Either both store
    `rotation3` or neither does; a missing `rotation3` is not the identity.

    Axis handling
    -------------
    If `left.axes` and `right.axes` differ, both operators are first embedded
    into a common axis basis before multiplication:

    The merged axis order preserves all of `left.axes`, then appends any
    right-only axes in their original order. Shared axes are aligned by symbol,
    even if their positions differ. Axes missing from one operator act
    trivially and therefore contribute an identity block along that coordinate.

    For example:

    For example, `(x, y)` composed with `(y, x)` aligns both operators to
    `(x, y)` by permutation. `(x, y)` composed with `(y, z)` aligns both to
    `(x, y, z)`, with the first operator acting as identity on `z` and the
    second as identity on `x`.

    Composition requires each operand's axis tuple to contain unique symbols.
    Repeated axes are rejected because they do not define an unambiguous
    coordinate alignment.

    Parameters
    ----------
    left : PointGroupElement
        Operator applied after `right`.
    right : PointGroupElement
        Operator applied before `left`.

    Returns
    -------
    PointGroupElement
        Composed linear operator expressed on the merged ordered axis basis.

    Raises
    ------
    ValueError
        If either operand has repeated axes.
    """
    _require_unique_axes(left.axes, role="left")
    _require_unique_axes(right.axes, role="right")

    merged = _merged_axes(left.axes, right.axes)
    if left.spin != right.spin:
        raise ValueError(
            "Cannot compose point-group elements with different spin policies "
            f"{left.spin!r} and {right.spin!r}."
        )
    left_irrep = _embed_irrep_to_axes(left.irrep, left.axes, merged)
    right_irrep = _embed_irrep_to_axes(right.irrep, right.axes, merged)
    left_rot3 = (
        left.rotation3
        if left.rotation3 is not None
        else (left_irrep if len(merged) == 3 and left.irrep.shape == (3, 3) else None)
    )
    right_rot3 = (
        right.rotation3
        if right.rotation3 is not None
        else (right_irrep if len(merged) == 3 and right.irrep.shape == (3, 3) else None)
    )
    if (left.rotation3 is None) != (right.rotation3 is None):
        if left_rot3 is None or right_rot3 is None:
            raise ValueError(
                "Cannot compose point-group elements unless both store rotation3 "
                "or neither does. A missing rotation3 is not the identity."
            )
    rotation3 = None
    if left.rotation3 is not None or right.rotation3 is not None:
        assert left_rot3 is not None and right_rot3 is not None
        rotation3 = sy.ImmutableDenseMatrix(sy.simplify(left_rot3 @ right_rot3))
    return PointGroupElement(
        irrep=sy.ImmutableDenseMatrix(sy.simplify(left_irrep @ right_irrep)),
        axes=merged,
        rotation3=rotation3,
        spin=left.spin,
    )


@PointGroupElement.register(PointGroupBasis)
def _(g: PointGroupElement, f: PointGroupBasis) -> Multiple[PointGroupBasis]:
    """
    Apply a generated group element directly to a point-group basis label.

    Unlike an abelian eigenfunction, a
    [`PointGroupBasis`][qten.pointgroups.basis.PointGroupBasis] need not be a
    one-dimensional eigenfunction of a single element. For example, in the
    two-dimensional `E` sector of `C4v`, a 90-degree rotation maps `x` to `y`.
    This implementation therefore transforms the stored polynomial
    representation and returns the transformed basis label rather than forcing
    a scalar phase.
    """
    if set(g.axes) != set(f.axes):
        raise ValueError(
            f"Axes of PointGroupElement and PointGroupBasis must match: {g.axes} != {f.axes}"
        )

    transformed_rep = sy.ImmutableDenseMatrix(g.euclidean_repr(f.order) @ f.rep)
    try:
        scale = next(entry for entry in transformed_rep if entry != 0)
    except StopIteration as exc:
        raise ValueError(f"{f} is a trivial basis function: zero") from exc
    transformed_basis = PointGroupBasis.from_rep(
        rep=transformed_rep,
        euclidean_basis=g.euclidean_basis(f.order),
        axes=g.axes,
        order=f.order,
        group=f.group,
        irrep=f.irrep,
        irrep_dim=f.irrep_dim,
        copy_index=f.copy_index,
        component_index=f.component_index,
    )
    return Multiple(sy.Abs(scale), transformed_basis)


@dataclass(frozen=True, init=False)
class PointGroupOpr(Opr, HasBase[AffineSpace]):
    r"""
    Affine point operation acting on polynomial coordinate functions.

    This class combines a linear [`PointGroupElement`][qten.pointgroups.elements.PointGroupElement]
    with a translation: \(x \mapsto gx + t\), where \(t\) is stored on
    `offset`. The linear part may belong to an abelian or a non-abelian group.

    Parameters
    ----------
    g : PointGroupElement
        Linear part of the affine transformation.
    offset : Offset | None
        Not accepted as a constructor argument. Passing a value raises
        `TypeError`. The constructor always starts at the origin. Use
        [`seitz`][qten.pointgroups.elements.PointGroupOpr.seitz] for an
        arbitrary translation, or
        [`fixpoint_at`][qten.pointgroups.elements.PointGroupOpr.fixpoint_at]
        to force a fixed point. The `offset` *attribute* stores the resulting
        translation.

    Attributes
    ----------
    g : PointGroupElement
        Linear part of the affine transformation.
    offset : Offset
        Translation part of the affine transformation, stored in the same
        affine space on which `g` acts.

    Notes
    -----
    The operator is initialized at the canonical origin of the identity affine
    basis. [`seitz`][qten.pointgroups.elements.PointGroupOpr.seitz] sets
    \(x\mapsto Rx+\tau\) for any \(\tau\).
    [`fixpoint_at`][qten.pointgroups.elements.PointGroupOpr.fixpoint_at] is the
    special case \(\tau=(I-R)c\).
    Applying the operator to a [`Spin`][qten.phys.spin.Spin] label or a
    spinful [`U1Basis`][qten.symbolics.hilbert_space.U1Basis] raises: a generic
    \(SU(2)\) factor produces a superposition. Use
    [`expand_spin`][qten.phys.spin.expand_spin] or
    [`hilbert_repr`][qten.pointgroups.ops.hilbert_repr].
    """

    g: PointGroupElement
    """
    Linear part of the affine transformation, represented exactly on the
    ordered coordinate axes of the operator's ambient affine space.
    """
    offset: Offset
    r"""
    Translation part of the affine transformation, stored in the same affine
    space on which `g` acts so the full map has the form
    \(x \mapsto gx + \mathrm{offset}\).
    """

    @classmethod
    def _from_parts(cls, g: PointGroupElement, offset: Offset) -> "PointGroupOpr":
        obj = object.__new__(cls)
        object.__setattr__(obj, "g", g)
        object.__setattr__(obj, "offset", offset)
        return obj

    def __init__(
        self,
        g: PointGroupElement,
        offset: Offset | None = None,
    ):
        if offset is not None:
            raise TypeError(
                "PointGroupOpr does not accept offset=... directly. "
                "Use PointGroupOpr.seitz(g, tau) or fixpoint_at(...) "
                "to set the translation."
            )
        dim = g.irrep.rows
        base = AffineSpace(basis=sy.ImmutableDenseMatrix.eye(dim))
        offset = Offset(rep=sy.ImmutableDenseMatrix([0] * dim), space=base)
        object.__setattr__(self, "g", g)
        object.__setattr__(self, "offset", offset)

    def base(self) -> AffineSpace:
        """
        Get the affine space where this element acts.

        Returns
        -------
        AffineSpace
            Acting space, identical to `offset.space`.
        """
        return self.offset.space

    @lru_cache(maxsize=None)
    def rebase(self, new_base: AffineSpace) -> "PointGroupOpr":
        """
        Re-express this transform in a different affine space basis.

        Parameters
        ----------
        new_base : AffineSpace
            Target affine space for the transformed representation.

        Returns
        -------
        PointGroupOpr
            New element with both linear and translation parts expressed in
            new_base coordinates.
        """
        old_base = self.offset.space
        B_old = old_base.basis
        if not isinstance(B_old, sy.ImmutableDenseMatrix):
            B_old = sy.ImmutableDenseMatrix(B_old)
        B_new = new_base.basis
        if not isinstance(B_new, sy.ImmutableDenseMatrix):
            B_new = sy.ImmutableDenseMatrix(B_new)

        irrep = self.g.irrep
        if not isinstance(irrep, sy.ImmutableDenseMatrix):
            irrep = sy.ImmutableDenseMatrix(irrep)

        change = B_new.inv() @ B_old
        new_irrep = change @ irrep @ change.inv()
        return PointGroupOpr._from_parts(
            g=self.g.with_irrep(sy.ImmutableDenseMatrix(new_irrep)),
            offset=self.offset.rebase(new_base),
        )

    def fixpoint_at(self, r: Offset, rebase: bool = False) -> "PointGroupOpr":
        r"""
        Return a transform with the same linear part whose invariant fixed point is `r`.

        For the affine action \(x \mapsto R x + t\), requiring \(r\) to be
        fixed means \(Rr + t = r\), so the translation must be
        \(t = (I - R)r\).

        Parameters
        ----------
        r : Offset
            Desired fixed point.
        rebase : bool, default `False`
            Base-handling mode when `r.space` differs from this transform's base:
            if `False`, rebase `r` to this transform's base and keep the
            returned transform in its current base; if `True`, rebase the
            transform to `r.space` and return the result there.

        Returns
        -------
        PointGroupOpr
            A new affine operator with the same linear part and with `r` as an
            invariant point.
        """
        t = self.rebase(r.space) if rebase and r.space != self.offset.space else self
        r_target = r if t.offset.space == r.space else r.rebase(t.offset.space)

        irrep = t.g.irrep
        if not isinstance(irrep, sy.ImmutableDenseMatrix):
            irrep = sy.ImmutableDenseMatrix(irrep)

        r_rep = r_target.rep
        if not isinstance(r_rep, sy.ImmutableDenseMatrix):
            r_rep = sy.ImmutableDenseMatrix(r_rep)

        ident = sy.eye(irrep.rows)
        if not isinstance(ident, sy.ImmutableDenseMatrix):
            ident = sy.ImmutableDenseMatrix(ident)

        fixed_offset = Offset(
            rep=sy.ImmutableDenseMatrix((ident - irrep) @ r_rep),
            space=t.offset.space,
        )
        return PointGroupOpr._from_parts(
            g=t.g.with_irrep(irrep),
            offset=fixed_offset,
        )

    @classmethod
    def seitz(
        cls,
        g: PointGroupElement,
        tau: Offset,
        *,
        rebase: bool = True,
    ) -> "PointGroupOpr":
        r"""Return the Seitz operator \(\{R\mid\tau\}\): \(x\mapsto Rx+\tau\).

        Unlike
        [`fixpoint_at`][qten.pointgroups.elements.PointGroupOpr.fixpoint_at],
        \(\tau\) need not be of the form \((I-R)c\). Half-translations, screws,
        and glides use this constructor.

        Parameters
        ----------
        g : PointGroupElement
            Linear part \(R\).
        tau : Offset
            Translation \(\tau\), in the same coordinate convention as the
            Hilbert-space site labels it will act on.
        rebase : bool, default True
            If true, express \(R\) in `tau.space`. If false, rebase `tau` onto
            the operator's native identity frame.

        Returns
        -------
        PointGroupOpr
            Affine map \(x\mapsto Rx+\tau\).
        """
        opr = cls(g)
        if rebase:
            opr = opr.rebase(tau.space)
            tau_used = tau
        elif tau.space == opr.offset.space:
            tau_used = tau
        else:
            tau_used = tau.rebase(opr.offset.space)
        if tau_used.dim != opr.g.irrep.rows:
            raise ValueError(
                "Seitz translation dimension must match the linear representation."
            )
        return cls._from_parts(opr.g, tau_used)

    def with_translation(self, tau: Offset, *, rebase: bool = False) -> "PointGroupOpr":
        """Return a copy with the same linear part and a new translation."""
        t = (
            self.rebase(tau.space)
            if rebase and tau.space != self.offset.space
            else self
        )
        tau_used = tau if t.offset.space == tau.space else tau.rebase(t.offset.space)
        if tau_used.dim != t.g.irrep.rows:
            raise ValueError(
                "Seitz translation dimension must match the linear representation."
            )
        return PointGroupOpr._from_parts(t.g, tau_used)

    def inv(self) -> "PointGroupOpr":
        r"""Return \(\{R\mid\tau\}^{-1}=\{R^{-1}\mid-R^{-1}\tau\}\)."""
        g_inv = self.g.inv()
        neg = Offset(
            sy.ImmutableDenseMatrix(sy.simplify(-(g_inv.irrep @ self.offset.rep))),
            self.offset.space,
        )
        return PointGroupOpr._from_parts(g_inv, neg)


@Operable.__matmul__.register
def _(left: PointGroupOpr, right: PointGroupOpr) -> PointGroupOpr:
    r"""Compose Seitz operators: \((left@right)(x)=left(right(x))\).

    \(\{R\mid\tau\}\{R'\mid\tau'\}=\{RR'\mid\tau+R\tau'\}\).
    """
    aligned = (
        left.rebase(right.offset.space)
        if left.offset.space != right.offset.space
        else left
    )
    return PointGroupOpr._from_parts(aligned.g @ right.g, aligned @ right.offset)


@PointGroupOpr.register(PointGroupBasis)
def _(t: PointGroupOpr, f: PointGroupBasis) -> Multiple[PointGroupBasis]:
    """Apply an affine wrapper to a Cartesian polynomial basis through its Cartesian linear part."""
    basis = sy.ImmutableDenseMatrix(t.offset.space.basis)
    dim = basis.rows
    if basis == sy.ImmutableDenseMatrix.eye(dim):
        return cast(Multiple[PointGroupBasis], t.g @ f)
    cart_irrep = sy.ImmutableDenseMatrix(sy.simplify(basis @ t.g.irrep @ basis.inv()))
    return cast(Multiple[PointGroupBasis], t.g.with_irrep(cart_irrep) @ f)


@lru_cache(
    maxsize=None
)  # The maximum number of Offset is restricted by the current system.
def _apply_point_group_opr_to_offset_cached(t: PointGroupOpr, offset: Offset) -> Offset:
    if offset.space != t.offset.space:
        t = t.rebase(offset.space)

    linear_rep = t.g.irrep
    if not isinstance(linear_rep, sy.ImmutableDenseMatrix):
        linear_rep = sy.ImmutableDenseMatrix(linear_rep)

    translation = t.offset.rep
    if not isinstance(translation, sy.ImmutableDenseMatrix):
        translation = sy.ImmutableDenseMatrix(translation)

    top = linear_rep.row_join(translation)
    bottom = sy.zeros(1, linear_rep.cols).row_join(sy.ones(1, 1))
    affine_rep = sy.ImmutableDenseMatrix(top.col_join(bottom))

    rep = offset.rep
    if not isinstance(rep, sy.ImmutableDenseMatrix):
        rep = sy.ImmutableDenseMatrix(rep)
    hom = rep.col_join(sy.ones(1, 1))
    new_hom = affine_rep @ hom
    new_rep = new_hom[:-1, :]
    return Offset(rep=sy.ImmutableDenseMatrix(new_rep), space=offset.space)


@PointGroupOpr.register(Offset)
def _(t: PointGroupOpr, offset: Offset) -> Offset:
    """
    Apply an affine operator to an [`Offset`][qten.geometries.spatials.Offset].

    This implementation rebases the transform into the input offset's space and
    then applies the homogeneous affine matrix in those coordinates.

    Parameters
    ----------
    t : PointGroupOpr
        The affine operator to apply. If its internal `offset.space` does
        not match `offset.space`, the transform is rebased to the Offset's space.
    offset : Offset
        The spatial offset (column vector) to transform.

    Returns
    -------
    Offset
        Transformed offset expressed in the same
        [`AffineSpace`][qten.geometries.spatials.AffineSpace] as the input
        `offset`.

    Notes
    -----
    After `PointGroupOpr.rebase`, the transform's linear part and `offset.rep` are
    all expressed in the same coordinate system, so the homogeneous affine
    action is valid directly.
    """
    return _apply_point_group_opr_to_offset_cached(t, offset)


@lru_cache(maxsize=None)
def _abelian_momentum_action_matrix(
    t: PointGroupOpr, real_space: AffineSpace
) -> sy.ImmutableDenseMatrix:
    if t.base() != real_space:
        t = t.rebase(real_space)

    linear_rep = t.g.irrep
    if not isinstance(linear_rep, sy.ImmutableDenseMatrix):
        linear_rep = sy.ImmutableDenseMatrix(linear_rep)

    return sy.ImmutableDenseMatrix(linear_rep.inv().T)


@lru_cache(
    maxsize=None
)  # The maximum number of Momentum is restricted by the current system.
def _apply_point_group_opr_to_momentum_cached(
    t: PointGroupOpr, k: Momentum
) -> Momentum:
    real_space = k.base().dual
    action = _abelian_momentum_action_matrix(t, real_space)

    rep = k.rep
    if not isinstance(rep, sy.ImmutableDenseMatrix):
        rep = sy.ImmutableDenseMatrix(rep)
    new_rep = action @ rep
    return Momentum(rep=sy.ImmutableDenseMatrix(new_rep), space=k.base())


@PointGroupOpr.register(Momentum)
def _(t: PointGroupOpr, k: Momentum) -> Momentum:
    r"""
    Apply an affine operator to a Momentum in fractional reciprocal coordinates.

    Assumptions
    -----------
    `k.rep` stores fractional coordinates in the reciprocal lattice basis.
    After `t.rebase(real_space)`, `t.g.irrep` is expressed in the same
    real-space coordinates as `real_space.basis`. Translations do not act on
    momenta, so only the linear part is used.

    If \(R\) is the real-space linear map in those coordinates, then reciprocal
    fractional coordinates transform contravariantly as
    \(k' = (R^{-1})^{\mathsf{T}} k\).

    Parameters
    ----------
    t : PointGroupOpr
        The affine operator to apply. If its base affine space does not
        match the real-space dual of `k`, it is rebased accordingly.
    k : Momentum
        The momentum expressed in fractional reciprocal coordinates of its
        reciprocal lattice basis.

    Returns
    -------
    Momentum
        Transformed momentum in the same reciprocal lattice space as `k`.
    """
    return _apply_point_group_opr_to_momentum_cached(t, k)


def _reject_spinful_matmul(kind: str) -> NoReturn:
    raise ValueError(
        f"{kind} @ a spinful label cannot return a single state: a generic "
        "SU(2) factor maps |s⟩ to a superposition. Use expand_spin, "
        "spinful_transform_basis, or hilbert_repr."
    )


def _orbital_u1basis(opr: Opr, psi: U1Basis) -> U1Basis:
    new_coef: sy.Expr = psi.coef
    new_base: list[object] = []
    for rep in psi.base:
        ret = opr(rep) if opr.allows(rep) else rep
        if isinstance(ret, Multiple):
            new_coef *= ret.coef
            new_base.append(ret.base)
        else:
            new_base.append(ret)
    return U1Basis(new_coef, tuple(new_base))


@PointGroupElement.register(Spin)
def _(g: PointGroupElement, spin: Spin) -> Spin:
    _reject_spinful_matmul("PointGroupElement")


@PointGroupOpr.register(Spin)
def _(opr: PointGroupOpr, spin: Spin) -> Spin:
    _reject_spinful_matmul("PointGroupOpr")


@PointGroupElement.register(U1Basis)
def _(g: PointGroupElement, psi: U1Basis) -> U1Basis:
    if any(as_spin(rep) is not None for rep in psi.base):
        _reject_spinful_matmul("PointGroupElement")
    return _orbital_u1basis(g, psi)


@PointGroupOpr.register(U1Basis)
def _(opr: PointGroupOpr, psi: U1Basis) -> U1Basis:
    if any(as_spin(rep) is not None for rep in psi.base):
        _reject_spinful_matmul("PointGroupOpr")
    return _orbital_u1basis(opr, psi)


def element_identity_key(
    element: PointGroupElement,
) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
    r"""Canonical identity key for a linear :class:`PointGroupElement`.

    Normalizes 3D ``rotation3=None`` to ``irrep`` so explicit and implicit 3D
    representations of the same operation match without double-counting, while
    preserving distinct 3D lifts for lower-dimensional operations (such as 2D
    :math:`\sigma_z` vs :math:`E`, or :math:`C_{2x}` vs :math:`\sigma_{xz}`).
    """
    irrep_key = tuple(round(float(sy.N(entry)), 6) for entry in element.irrep)
    if element.rotation3 is not None:
        rot3_key: tuple[float, ...] | None = tuple(
            round(float(sy.N(entry)), 6) for entry in element.rotation3
        )
    elif element.irrep.shape == (3, 3):
        rot3_key = irrep_key
    else:
        rot3_key = None
    return irrep_key, rot3_key


def is_identity_element(element: PointGroupElement) -> bool:
    """Return True iff ``element`` is the identity on both ``irrep`` and ``rotation3``."""
    ident = sy.ImmutableDenseMatrix.eye(element.irrep.rows)
    if not sy.simplify(element.irrep - ident).equals(sy.zeros(*element.irrep.shape)):
        return False
    if element.rotation3 is not None:
        eye3 = sy.ImmutableDenseMatrix.eye(3)
        if not sy.simplify(element.rotation3 - eye3).equals(sy.zeros(3, 3)):
            return False
    return True


def seitz_identity_key(
    opr: PointGroupOpr,
) -> tuple[tuple[float, ...], tuple[float, ...] | None, tuple[object, ...]]:
    r"""Canonical identity key for ``{R | tau}`` modulo primitive-cell translations.

    Delegates the linear key to :func:`element_identity_key` so
    :class:`FinitePointGroup`, :class:`MagneticPointGroup`,
    :class:`SpaceGroup`, and :class:`MagneticSpaceGroup` share one operation
    identity contract.
    """
    irrep_key, rot3_key = element_identity_key(opr.g)
    tau = opr.offset.fractional()
    tau_key = []
    for i in range(tau.dim):
        value = sy.nsimplify(sy.simplify(tau.rep[i, 0]))
        tau_key.append(0 if value == 0 else value)
    return irrep_key, rot3_key, tuple(tau_key)
