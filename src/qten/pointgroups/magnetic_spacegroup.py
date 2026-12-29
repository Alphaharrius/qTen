r"""Exact magnetic space groups (Types I, II, III, and IV).

This module implements exact symbolic magnetic space groups (Shubnikov factor
groups :math:`G / T`) relative to a **primitive unitary translation lattice**
:math:`\Lambda \cong \mathbb{Z}^d` with direct basis :math:`A`:

- **Type I (Fedorov / colorless)**: unitary space group (:math:`G = H`, no
  antiunitary operations).
- **Type II (Grey)**: :math:`G = H \cup \Theta H`, containing pure time
  reversal :math:`(\{I \mid 0\}, \epsilon=1)` modulo :math:`\Lambda`.
- **Type III (Black-and-white point group)**: index-2 unitary subgroup
  :math:`H` with antiunitary coset whose linear parts are disjoint from
  :math:`H` (no pure time reversal and no anti-translation).
- **Type IV (Black-and-white Bravais lattice)**: :math:`G = H \cup
  \{I \mid t_0\}' H` with a unique anti-translation :math:`t_0 \notin \Lambda`
  satisfying :math:`2 t_0 \in \Lambda` and :math:`(R_h - I) t_0 \in \Lambda`
  for every :math:`h \in H`.

Exact vs. Numeric Construction
------------------------------
All standard constructors (`MagneticSpaceGroup`, `from_generators`,
`from_operations`, `from_placed_point_group`, `type_i`, `type_ii`, `type_iii`,
`type_iv`, `shift_origin`, `canonicalize`) perform **strictly exact** symbolic
arithmetic and forbid ``sympy.Float`` or floating-point snapping. Approximate
numerical inputs (e.g. from external symmetry finders) must opt in explicitly
via :meth:`MagneticSpaceGroup.from_numeric`, which rationalizes entries within
user-specified tolerances and returns a :class:`NumericImportReport`.

Integer Translation-Defect Cocycle
----------------------------------
For the stored section :math:`s(g) = (\{R_g \mid \tau_g\}, \epsilon_g)` on the
primitive affine frame :math:`A`, composition obeys

.. math::

    s(g)\, s(h) = T_{L(g, h)}\, s(g h),
    \qquad L(g, h) = \tau_g + R_g \tau_h - \tau_{gh} \in \mathbb{Z}^d.

At construction time, :class:`MagneticSpaceGroup` builds read-only integer
tables ``mul_table``, ``inverse_table``, and ``translation_defects`` and
exhaustively verifies the integer-level associativity identity

.. math::

    L(g, h) + L(g h, \ell) = R_g L(h, \ell) + L(g, h \ell)

for all :math:`g, h, \ell \in G / T` (independent of antiunitary complex
conjugation and independent of any numerical matrix representation).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import sympy as sy

from ..geometries import AffineSpace, Lattice, Offset, ReciprocalLattice
from ..linalg._numerics import validate_nonneg_finite
from ..symbolics import HilbertSpace, MomentumBlockSpace, MomentumSpace, U1Basis
from ..utils.devices import Device
from .elements import PointGroupElement, PointGroupOpr
from .finite import FinitePointGroup
from .magnetic import (
    MagneticOpr,
    MagneticPointElement,
    MagneticPointGroup,
    PlacedMagneticPointGroup,
)
from .spacegroup import SpaceGroup

if TYPE_CHECKING:
    from ..linalg.tensors import Tensor
    from .action import BoundMagneticAction

MagneticSpaceGroupType = Literal["I", "II", "III", "IV"]


@dataclass(frozen=True)
class NumericImportReport:
    """Approximation diagnostics returned by :meth:`MagneticSpaceGroup.from_numeric`."""

    max_matrix_error: float
    max_translation_error: float
    max_orthogonality_error: float
    denominator_limit: int
    n_input_operations: int
    n_group_operations: int


# ---------------------------------------------------------------------------
# Strict exact symbolic arithmetic helpers (NO sy.Float, NO float_tol snap)
# ---------------------------------------------------------------------------


def _require_exact_real(expr: Any, label: str) -> sy.Expr:
    """Validate and simplify an exact real symbolic scalar, rejecting all floats."""
    if isinstance(expr, bool):
        raise ValueError(f"{label} must be an exact real number, got bool {expr!r}.")
    if isinstance(expr, (float, complex, np.floating, np.complexfloating)):
        raise ValueError(
            f"{label} received floating-point value {expr!r}. Exact MagneticSpaceGroup "
            "construction forbids floating-point inputs; pass exact sympy.Rational/Integer "
            "expressions or use MagneticSpaceGroup.from_numeric(...)."
        )
    if isinstance(expr, (int, np.integer)):
        return sy.Integer(int(expr))
    if isinstance(expr, Fraction):
        return sy.Rational(expr.numerator, expr.denominator)
    if not isinstance(expr, sy.Expr):
        raise TypeError(
            f"{label} must be an exact int, Fraction, or sympy.Expr, "
            f"got {type(expr).__name__}."
        )
    if expr.atoms(sy.Float):
        raise ValueError(
            f"{label} contains sympy.Float ({expr!r}). Exact MagneticSpaceGroup "
            "construction forbids floating-point atoms; use exact symbolic numbers "
            "or MagneticSpaceGroup.from_numeric(...)."
        )
    if expr.free_symbols:
        raise ValueError(
            f"{label} contains symbolic free variables {sorted(expr.free_symbols, key=str)}."
        )
    if expr.has(sy.oo, -sy.oo, sy.zoo, sy.nan) or expr.is_finite is False:
        raise ValueError(f"{label} must be finite, got {expr!r}.")

    val = sy.simplify(expr)
    if val.atoms(sy.Float):
        raise ValueError(
            f"{label} simplified to a floating-point expression ({val!r}), which is forbidden."
        )
    if val.has(sy.oo, -sy.oo, sy.zoo, sy.nan) or val.is_finite is False:
        raise ValueError(f"{label} must be finite, got {val!r}.")

    if val.is_real is False:
        raise ValueError(f"{label} must be real, got {val!r}.")
    if val.is_real is not True:
        im_part = sy.simplify(sy.im(val))
        if im_part != 0:
            raise ValueError(f"{label} must be real, got {val!r} (imag={im_part!r}).")
    return val


def _require_exact_matrix(mat: sy.MatrixBase, label: str) -> sy.ImmutableDenseMatrix:
    """Validate every entry of ``mat`` as an exact real SymPy expression."""
    entries = [
        [_require_exact_real(mat[i, j], f"{label}[{i},{j}]") for j in range(mat.cols)]
        for i in range(mat.rows)
    ]
    return sy.ImmutableDenseMatrix(entries)


def _is_strict_zero(expr: sy.Expr) -> bool:
    """Return True iff an already-validated exact real expression equals zero."""
    if expr == 0:
        return True
    if isinstance(expr, sy.Rational):
        return False
    s = sy.simplify(expr)
    if s == 0 or s.is_zero is True:
        return True
    if s.is_zero is False:
        return False
    r = sy.radsimp(s)
    if r == 0 or r.is_zero is True:
        return True
    if r.is_zero is False:
        return False
    e = sy.together(sy.expand(r))
    return bool(e == 0 or e.is_zero is True)


def _is_strict_zero_matrix(mat: sy.MatrixBase) -> bool:
    return all(
        _is_strict_zero(mat[i, j]) for i in range(mat.rows) for j in range(mat.cols)
    )


def _strict_int_value(expr: sy.Expr, label: str) -> int:
    """Convert an exact real expression to ``int`` iff it is strictly an integer."""
    val = _require_exact_real(expr, label)
    if isinstance(val, sy.Integer):
        return int(val)
    if isinstance(val, sy.Rational):
        raise ValueError(f"{label} must be an exact integer, got rational {val}.")
    s = sy.radsimp(sy.simplify(val))
    if isinstance(s, sy.Integer):
        return int(s)
    if s.is_integer is True:
        n = int(s)
        if _is_strict_zero(s - sy.Integer(n)):
            return n
    raise ValueError(f"{label} must be an exact integer, got {val!r}.")


def _strict_is_integer_vector(vec: sy.MatrixBase) -> tuple[bool, tuple[int, ...]]:
    """Return ``(True, ints)`` iff column vector ``vec`` is strictly in ``Z^d``."""
    if vec.cols != 1:
        raise ValueError(f"Expected column vector, got shape {tuple(vec.shape)}.")
    out: list[int] = []
    for i in range(vec.rows):
        try:
            out.append(_strict_int_value(vec[i, 0], f"vector[{i}]"))
        except ValueError:
            return False, ()
    return True, tuple(out)


def _strict_int_matrix(mat: sy.MatrixBase, label: str) -> tuple[tuple[int, ...], ...]:
    """Convert an exact matrix to integer row tuples, raising if any entry is non-integer."""
    rows: list[tuple[int, ...]] = []
    for i in range(mat.rows):
        row = tuple(
            _strict_int_value(mat[i, j], f"{label}[{i},{j}]") for j in range(mat.cols)
        )
        rows.append(row)
    return tuple(rows)


def _strict_split_cell_and_frac(
    vec: sy.MatrixBase,
) -> tuple[tuple[int, ...], sy.ImmutableDenseMatrix]:
    """Split an exact real column vector into ``(cell in Z^d, frac in [0, 1)^d)``."""
    if vec.cols != 1:
        raise ValueError(f"Expected column vector, got shape {tuple(vec.shape)}.")
    cells: list[int] = []
    fracs: list[sy.Expr] = []
    for i in range(vec.rows):
        val = _require_exact_real(vec[i, 0], f"translation[{i}]")
        if isinstance(val, sy.Integer):
            cells.append(int(val))
            fracs.append(sy.Integer(0))
        elif isinstance(val, sy.Rational):
            p, q = int(val.p), int(val.q)
            c = p // q
            cells.append(c)
            fracs.append(sy.Rational(p - c * q, q))
        else:
            fl = sy.simplify(sy.floor(val))
            if not isinstance(fl, sy.Integer):
                raise ValueError(
                    f"Cannot determine exact integer floor of coordinate {val!r}."
                )
            c = int(fl)
            f = sy.simplify(val - sy.Integer(c))
            if _is_strict_zero(f - sy.Integer(1)):
                c += 1
                f = sy.Integer(0)
            elif _is_strict_zero(f):
                f = sy.Integer(0)
            else:
                if (
                    sy.simplify(f > 0) is not sy.true
                    or sy.simplify(f < 1) is not sy.true
                ):
                    raise ValueError(
                        f"Failed exact [0, 1) reduction for coordinate {val!r} (got frac={f!r})."
                    )
            cells.append(c)
            fracs.append(f)
    return tuple(cells), sy.ImmutableDenseMatrix(fracs)


def _int_matrix_det(rows: tuple[tuple[int, ...], ...]) -> int:
    """Exact integer determinant via SymPy integer matrix."""
    mat = sy.Matrix([[sy.Integer(v) for v in row] for row in rows])
    return int(mat.det())


def _require_exact_direct_space(
    space: Lattice | AffineSpace,
) -> tuple[
    AffineSpace, Lattice | None, sy.ImmutableDenseMatrix, sy.ImmutableDenseMatrix
]:
    """Validate direct lattice/affine space and return ``(frame, lattice, basis, metric)``."""
    if isinstance(space, ReciprocalLattice):
        raise TypeError(
            "MagneticSpaceGroup expects a direct Lattice or AffineSpace, "
            "got ReciprocalLattice. Pass recip_lattice.dual instead."
        )
    if not isinstance(space, AffineSpace):
        raise TypeError(
            f"lattice must be a Lattice or AffineSpace, got {type(space).__name__}."
        )
    basis = _require_exact_matrix(space.basis, "lattice.basis")
    if basis.rows != basis.cols:
        raise ValueError(
            f"lattice.basis must be square, got shape {tuple(basis.shape)}."
        )
    if _is_strict_zero(sy.simplify(basis.det())):
        raise ValueError("lattice.basis must be invertible.")
    frame = AffineSpace(basis=basis)
    lat = space if isinstance(space, Lattice) else None
    metric = sy.ImmutableDenseMatrix(sy.simplify(basis.T @ basis))
    return frame, lat, basis, metric


# ---------------------------------------------------------------------------
# Normalized exact operation and exact linear signature lookup
# ---------------------------------------------------------------------------


def _make_opr(elem: PointGroupElement, offset: Offset[AffineSpace]) -> PointGroupOpr:
    return PointGroupOpr._from_parts(elem, offset)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class _NormalizedOp:
    opr: MagneticOpr
    r_int: tuple[tuple[int, ...], ...]
    tau_exact: sy.ImmutableDenseMatrix
    rot3: sy.ImmutableDenseMatrix | None
    antiunitary: bool


def _is_linear_identity(
    r_int: tuple[tuple[int, ...], ...],
    rot3: sy.ImmutableDenseMatrix | None,
) -> bool:
    dim = len(r_int)
    for i in range(dim):
        for j in range(dim):
            if r_int[i][j] != (1 if i == j else 0):
                return False
    if rot3 is not None and not _is_strict_zero_matrix(rot3 - sy.eye(3)):
        return False
    return True


def _resolve_exact_embedding(
    embedding: sy.MatrixBase | None,
    axes: tuple[sy.Symbol, ...],
    dim: int,
    *,
    label: str = "embedding",
) -> sy.ImmutableDenseMatrix:
    """Return an exact ``(3, dim)`` orthonormal embedding ``E`` (``E^T E = I_d``).

    When ``embedding`` is omitted, infers the canonical coordinate embedding for
    ``dim == 3`` (identity) or distinct standard axes from ``("x", "y", "z")``.
    """
    if dim > 3:
        raise ValueError(f"rotation3 requires spatial dimension d <= 3, got d={dim}.")
    if embedding is not None:
        emb = _require_exact_matrix(embedding, label)
        if emb.shape != (3, dim):
            raise ValueError(
                f"{label} must have shape (3, {dim}), got {tuple(emb.shape)}."
            )
        if not _is_strict_zero_matrix(sy.simplify(emb.T @ emb - sy.eye(dim))):
            raise ValueError(
                f"{label} must be an orthonormal 3x{dim} embedding (E^T E = I_{dim})."
            )
        return emb
    if dim == 3:
        return sy.ImmutableDenseMatrix.eye(3)
    axis_map = {"x": 0, "y": 1, "z": 2}
    names = tuple(ax.name for ax in axes)
    if len(set(names)) != dim or any(name not in axis_map for name in names):
        raise ValueError(
            f"Cannot infer 3D embedding for custom {dim}D axes {axes!r} when rotation3 "
            f"is present; pass an explicit exact (3, {dim}) orthonormal embedding matrix."
        )
    mat = sy.zeros(3, dim)
    for col, name in enumerate(names):
        mat[axis_map[name], col] = sy.Integer(1)
    return sy.ImmutableDenseMatrix(mat)


def _normalize_exact_operation(
    raw_op: MagneticOpr | PointGroupOpr,
    frame: AffineSpace,
    basis: sy.ImmutableDenseMatrix,
    metric: sy.ImmutableDenseMatrix,
    *,
    embedding: sy.ImmutableDenseMatrix | None = None,
    label: str,
) -> _NormalizedOp:
    """Validate exactness, lattice integrality, and Euclidean orthogonality of an operation."""
    if isinstance(raw_op, MagneticOpr):
        mag_op = raw_op
    elif isinstance(raw_op, PointGroupOpr):
        mag_op = MagneticOpr(opr=raw_op, antiunitary=False)
    else:
        raise TypeError(
            f"{label} must be MagneticOpr or PointGroupOpr, got {type(raw_op).__name__}."
        )

    dim = frame.dim
    src_space = mag_op.opr.offset.space
    if src_space.dim != dim:
        raise ValueError(
            f"{label} dimension {src_space.dim} does not match lattice dimension {dim}."
        )
    if len(mag_op.opr.g.axes) != dim:
        raise ValueError(
            f"{label} axes length {len(mag_op.opr.g.axes)} does not match lattice dimension {dim}."
        )

    # Validate raw matrices/offsets BEFORE rebasing so sy.Float atoms cannot cancel silently.
    src_basis = _require_exact_matrix(src_space.basis, f"{label}.space.basis")
    src_irrep = _require_exact_matrix(mag_op.opr.g.irrep, f"{label}.irrep")
    src_tau = _require_exact_matrix(mag_op.opr.offset.rep, f"{label}.offset")
    rot3: sy.ImmutableDenseMatrix | None = None
    if mag_op.opr.g.rotation3 is not None:
        rot3 = _require_exact_matrix(mag_op.opr.g.rotation3, f"{label}.rotation3")
        if rot3.shape != (3, 3):
            raise ValueError(
                f"{label}.rotation3 must have shape (3, 3), got {tuple(rot3.shape)}."
            )
        if not _is_strict_zero_matrix(sy.simplify(rot3.T @ rot3 - sy.eye(3))):
            raise ValueError(f"{label}.rotation3 is not an orthogonal O(3) matrix.")

    # Express in primitive affine frame without supercell wrapping.
    if _is_strict_zero_matrix(src_basis - basis):
        r_dir_sy = src_irrep
        tau_dir_sy = src_tau
    else:
        change = sy.ImmutableDenseMatrix(sy.simplify(basis.inv() @ src_basis))
        change_inv = sy.ImmutableDenseMatrix(sy.simplify(src_basis.inv() @ basis))
        r_dir_sy = sy.ImmutableDenseMatrix(sy.simplify(change @ src_irrep @ change_inv))
        tau_dir_sy = sy.ImmutableDenseMatrix(sy.simplify(change @ src_tau))

    try:
        r_int = _strict_int_matrix(r_dir_sy, f"{label}.R_dir")
    except ValueError as exc:
        raise ValueError(
            f"{label} is incompatible with the primitive Bravais lattice: "
            f"R_dir is not an exact integer matrix ({r_dir_sy.tolist()})."
        ) from exc

    det_r = _int_matrix_det(r_int)
    if abs(det_r) != 1:
        raise ValueError(
            f"{label} direct matrix is not unimodular (det(R_dir)={det_r}, expected ±1)."
        )

    r_int_sy = sy.ImmutableDenseMatrix([[sy.Integer(v) for v in row] for row in r_int])
    if not _is_strict_zero_matrix(sy.simplify(r_int_sy.T @ metric @ r_int_sy - metric)):
        raise ValueError(
            f"{label} is not a Euclidean isometry of the lattice metric "
            "(R_dir^T A^T A R_dir != A^T A)."
        )

    if rot3 is not None:
        emb = _resolve_exact_embedding(embedding, mag_op.opr.g.axes, dim)
        r_cart_sy = sy.ImmutableDenseMatrix(sy.simplify(basis @ r_int_sy @ basis.inv()))
        if not _is_strict_zero_matrix(sy.simplify(rot3 @ emb - emb @ r_cart_sy)):
            raise ValueError(
                f"{label}.rotation3 is incompatible with the {dim}D Cartesian linear "
                "action under embedding E (R_3 E != E R_cart). For tilted 1D/2D planes, "
                "pass the explicit orthonormal 3xd embedding matrix."
            )

    clean_elem = PointGroupElement(
        irrep=r_int_sy,
        axes=mag_op.opr.g.axes,
        rotation3=rot3,
        spin=mag_op.opr.g.spin,
    )
    clean_opr = _make_opr(
        clean_elem,
        Offset(rep=tau_dir_sy, space=frame),
    )
    return _NormalizedOp(
        opr=MagneticOpr(opr=clean_opr, antiunitary=mag_op.antiunitary),
        r_int=r_int,
        tau_exact=tau_dir_sy,
        rot3=rot3,
        antiunitary=mag_op.antiunitary,
    )


class _LinearSignatureIndex:
    """Exact hash-bucketed index for ``(R_dir_int, rotation3, antiunitary)``."""

    def __init__(self) -> None:
        self._buckets: dict[
            tuple[tuple[tuple[int, ...], ...], bool],
            list[tuple[sy.ImmutableDenseMatrix | None, int]],
        ] = {}

    def get(
        self,
        r_int: tuple[tuple[int, ...], ...],
        rot3: sy.ImmutableDenseMatrix | None,
        antiunitary: bool,
    ) -> int | None:
        bucket = self._buckets.get((r_int, antiunitary))
        if bucket is None:
            return None
        for stored_rot3, idx in bucket:
            if rot3 is None and stored_rot3 is None:
                return idx
            if (
                rot3 is not None
                and stored_rot3 is not None
                and _is_strict_zero_matrix(rot3 - stored_rot3)
            ):
                return idx
        return None

    def add(
        self,
        r_int: tuple[tuple[int, ...], ...],
        rot3: sy.ImmutableDenseMatrix | None,
        antiunitary: bool,
        idx: int,
    ) -> None:
        key = (r_int, antiunitary)
        self._buckets.setdefault(key, []).append((rot3, idx))


def _compose_norm_ops(
    left: _NormalizedOp,
    right: _NormalizedOp,
    frame: AffineSpace,
    *,
    reduce_translation: bool,
) -> _NormalizedOp:
    """Compose two normalized operations in ``frame`` exactly."""
    dim = frame.dim
    r_int = tuple(
        tuple(
            sum(left.r_int[i][k] * right.r_int[k][j] for k in range(dim))
            for j in range(dim)
        )
        for i in range(dim)
    )
    r_left_sy = left.opr.opr.g.irrep
    tau_raw = sy.ImmutableDenseMatrix(
        sy.simplify(left.tau_exact + r_left_sy @ right.tau_exact)
    )
    if reduce_translation:
        _, tau_out = _strict_split_cell_and_frac(tau_raw)
    else:
        tau_out = tau_raw

    rot3: sy.ImmutableDenseMatrix | None = None
    if left.rot3 is not None and right.rot3 is not None:
        rot3 = sy.ImmutableDenseMatrix(sy.simplify(left.rot3 @ right.rot3))

    anti = left.antiunitary ^ right.antiunitary
    r_int_sy = sy.ImmutableDenseMatrix([[sy.Integer(v) for v in row] for row in r_int])
    elem = PointGroupElement(
        irrep=r_int_sy,
        axes=left.opr.opr.g.axes,
        rotation3=rot3,
        spin=left.opr.opr.g.spin,
    )
    opr = _make_opr(elem, Offset(rep=tau_out, space=frame))
    return _NormalizedOp(
        opr=MagneticOpr(opr=opr, antiunitary=anti),
        r_int=r_int,
        tau_exact=tau_out,
        rot3=rot3,
        antiunitary=anti,
    )


def _invert_norm_op(
    op: _NormalizedOp,
    frame: AffineSpace,
    *,
    reduce_translation: bool,
) -> _NormalizedOp:
    """Compute exact inverse of a normalized operation in ``frame``."""
    g_inv = op.opr.opr.g.inv()
    r_int = _strict_int_matrix(g_inv.irrep, "R_dir_inv")
    tau_raw = sy.ImmutableDenseMatrix(sy.simplify(-(g_inv.irrep @ op.tau_exact)))
    if reduce_translation:
        _, tau_out = _strict_split_cell_and_frac(tau_raw)
    else:
        tau_out = tau_raw
    r_int_sy = sy.ImmutableDenseMatrix([[sy.Integer(v) for v in row] for row in r_int])
    rot3 = g_inv.rotation3
    elem = PointGroupElement(
        irrep=r_int_sy,
        axes=op.opr.opr.g.axes,
        rotation3=rot3,
        spin=op.opr.opr.g.spin,
    )
    opr = _make_opr(elem, Offset(rep=tau_out, space=frame))
    return _NormalizedOp(
        opr=MagneticOpr(opr=opr, antiunitary=op.antiunitary),
        r_int=r_int,
        tau_exact=tau_out,
        rot3=rot3,
        antiunitary=op.antiunitary,
    )


def _identity_norm_op(template: _NormalizedOp, frame: AffineSpace) -> _NormalizedOp:
    dim = frame.dim
    r_int = tuple(tuple(1 if i == j else 0 for j in range(dim)) for i in range(dim))
    r_sy = sy.ImmutableDenseMatrix.eye(dim)
    tau_sy = sy.ImmutableDenseMatrix.zeros(dim, 1)
    rot3 = sy.ImmutableDenseMatrix.eye(3) if template.rot3 is not None else None
    elem = PointGroupElement(
        irrep=r_sy,
        axes=template.opr.opr.g.axes,
        rotation3=rot3,
        spin=template.opr.opr.g.spin,
    )
    opr = _make_opr(elem, Offset(rep=tau_sy, space=frame))
    return _NormalizedOp(
        opr=MagneticOpr(opr=opr, antiunitary=False),
        r_int=r_int,
        tau_exact=tau_sy,
        rot3=rot3,
        antiunitary=False,
    )


def _order_norm_ops(ops: Sequence[_NormalizedOp]) -> tuple[_NormalizedOp, ...]:
    """Order unitary identity first, remaining unitary next, antiunitary coset last.

    Within the antiunitary coset, pure time reversal (Type II) or the unique
    anti-translation (Type IV) is placed first.
    """
    ident: list[_NormalizedOp] = []
    unitary: list[_NormalizedOp] = []
    anti_lin_id: list[_NormalizedOp] = []
    anti_other: list[_NormalizedOp] = []
    for op in ops:
        lin_id = _is_linear_identity(op.r_int, op.rot3)
        if not op.antiunitary and lin_id:
            ident.append(op)
        elif not op.antiunitary:
            unitary.append(op)
        elif lin_id:
            anti_lin_id.append(op)
        else:
            anti_other.append(op)
    return tuple(ident + unitary + anti_lin_id + anti_other)


def _max_abs_int_array(arr: np.ndarray) -> int:
    """Return exact Python ``int`` max absolute value, safe even for ``INT64_MIN = -2**63``."""
    if arr.size == 0:
        return 0
    return max(abs(int(arr.min())), abs(int(arr.max())))


def _verify_integer_associativity(
    mul_table: np.ndarray,
    inverse_table: np.ndarray,
    translation_defects: np.ndarray,
    r_mats: np.ndarray,
    identity_index: int,
) -> None:
    """Verify exact group associativity and integer translation-defect 2-cocycle.

    Checks for all ``g, h, l`` in ``O(|G|^2 d)`` scratch memory:
      1. ``(g * h) * l == g * (h * l)``
      2. ``L(g, h) + L(g * h, l) == R_g @ L(h, l) + L(g, h * l)``
      3. ``g * inv(g) == inv(g) * g == identity_index`` and
         ``e * g == g * e == g``.
    """
    order = int(mul_table.shape[0])
    dim = int(translation_defects.shape[2])
    idx_all = np.arange(order, dtype=np.int64)

    if not (
        np.array_equal(mul_table[identity_index, :], idx_all)
        and np.array_equal(mul_table[:, identity_index], idx_all)
    ):
        raise ValueError("Identity element fails left/right unit law in mul_table.")

    if not (
        np.all(mul_table[idx_all, inverse_table] == identity_index)
        and np.all(mul_table[inverse_table, idx_all] == identity_index)
    ):
        raise ValueError("inverse_table fails g * g^-1 = g^-1 * g = e.")

    # Check multiplication table associativity slice-by-slice in O(|G|^2) memory.
    for g in range(order):
        lhs_mul_g = mul_table[mul_table[g, :][:, None], idx_all[None, :]]
        rhs_mul_g = mul_table[g, mul_table]
        if not np.array_equal(lhs_mul_g, rhs_mul_g):
            h_i, l_i = (int(v) for v in np.argwhere(lhs_mul_g != rhs_mul_g)[0])
            raise ValueError(
                f"Multiplication table violates associativity at triple ({g}, {h_i}, {l_i})."
            )

    # Guard against int64 overflow using Python big-int extrema (safe against INT64_MIN = -2**63).
    max_r = _max_abs_int_array(r_mats)
    max_l = _max_abs_int_array(translation_defects)
    safe_for_int64 = (dim * max_r * max_l + 2 * max_l) < (1 << 60)

    if safe_for_int64:
        for g in range(order):
            gh_row = mul_table[g, :]
            lhs_g = (
                translation_defects[g, :, None, :]
                + translation_defects[gh_row[:, None], idx_all[None, :], :]
            )
            r_l_hl = np.einsum("ij,hlj->hli", r_mats[g], translation_defects)
            rhs_g = r_l_hl + translation_defects[g, mul_table, :]
            if not np.array_equal(lhs_g, rhs_g):
                h_i, l_i = (
                    int(v) for v in np.argwhere(np.any(lhs_g != rhs_g, axis=-1))[0]
                )
                raise ValueError(
                    "Integer translation-defect associativity failed at "
                    f"(g={g}, h={h_i}, l={l_i}): "
                    f"L(g,h)+L(gh,l)={lhs_g[h_i, l_i].tolist()} != "
                    f"R_g L(h,l)+L(g,hl)={rhs_g[h_i, l_i].tolist()}."
                )
    else:
        for g in range(order):
            r_g = [[int(r_mats[g, i, j]) for j in range(dim)] for i in range(dim)]
            for h in range(order):
                gh = int(mul_table[g, h])
                l_gh = [int(translation_defects[g, h, i]) for i in range(dim)]
                for ell in range(order):
                    hl = int(mul_table[h, ell])
                    lhs_v = [
                        l_gh[i] + int(translation_defects[gh, ell, i])
                        for i in range(dim)
                    ]
                    l_hl = [int(translation_defects[h, ell, j]) for j in range(dim)]
                    rhs_v = [
                        sum(r_g[i][j] * l_hl[j] for j in range(dim))
                        + int(translation_defects[g, hl, i])
                        for i in range(dim)
                    ]
                    if lhs_v != rhs_v:
                        raise ValueError(
                            "Integer translation-defect associativity failed at "
                            f"(g={g}, h={h}, l={ell}): {lhs_v} != {rhs_v}."
                        )


def _check_int64(val: int, label: str) -> int:
    if val < -(1 << 63) or val >= (1 << 63):
        raise OverflowError(f"{label} integer {val} exceeds signed 64-bit range.")
    return val


def _extract_unitary_seitz(
    unitary_generators: SpaceGroup
    | "MagneticSpaceGroup"
    | Sequence[MagneticOpr | PointGroupOpr],
    frame: AffineSpace,
) -> tuple[MagneticOpr, ...]:
    if isinstance(unitary_generators, SpaceGroup):
        ops = tuple(
            MagneticOpr(opr=op, antiunitary=False) for op in unitary_generators.elements
        )
    elif isinstance(unitary_generators, MagneticSpaceGroup):
        if unitary_generators.group_type != "I":
            raise ValueError(
                "Expected a Type-I unitary MagneticSpaceGroup, "
                f"got Type {unitary_generators.group_type!r}."
            )
        if not _is_strict_zero_matrix(unitary_generators.frame.basis - frame.basis):
            raise ValueError(
                "Provided unitary MagneticSpaceGroup has a different lattice basis than target lattice."
            )
        ops = unitary_generators.operations
    else:
        raw = tuple(unitary_generators)
        if not raw:
            raise ValueError("Expected at least one unitary space-group generator.")
        converted: list[MagneticOpr] = []
        for idx, item in enumerate(raw):
            if isinstance(item, MagneticOpr):
                if item.antiunitary:
                    raise ValueError(
                        f"unitary_generators[{idx}] has antiunitary=True; "
                        "only unitary generators are allowed here."
                    )
                converted.append(item)
            elif isinstance(item, PointGroupOpr):
                converted.append(MagneticOpr(opr=item, antiunitary=False))
            else:
                raise TypeError(
                    f"unitary_generators[{idx}] must be MagneticOpr or PointGroupOpr, "
                    f"got {type(item).__name__}."
                )
        ops = tuple(converted)
    if not ops:
        raise ValueError("Expected at least one unitary space-group generator.")
    return ops


def _parse_exact_vector_in_frame(
    vec: Offset[Any] | sy.MatrixBase | Sequence[Any],
    frame: AffineSpace,
    basis: sy.ImmutableDenseMatrix,
    *,
    label: str,
) -> sy.ImmutableDenseMatrix:
    """Convert an Offset or exact direct coordinate vector into a column matrix in ``frame``."""
    dim = frame.dim
    if isinstance(vec, Offset):
        if isinstance(vec.space, ReciprocalLattice):
            raise TypeError(
                f"{label} must be a direct-space Offset, got ReciprocalLattice."
            )
        if vec.dim != dim:
            raise ValueError(
                f"{label} dimension {vec.dim} does not match lattice dimension {dim}."
            )
        src_basis = _require_exact_matrix(vec.space.basis, f"{label}.space.basis")
        src_rep = _require_exact_matrix(vec.rep, f"{label}.rep")
        if _is_strict_zero_matrix(src_basis - basis):
            return src_rep
        return sy.ImmutableDenseMatrix(sy.simplify(basis.inv() @ src_basis @ src_rep))
    if isinstance(vec, sy.MatrixBase):
        col = _require_exact_matrix(vec, label)
        if col.shape == (1, dim):
            col = sy.ImmutableDenseMatrix(col.T)
        elif col.shape != (dim, 1):
            raise ValueError(
                f"{label} must have shape {(dim, 1)}, got {tuple(col.shape)}."
            )
        return col
    if isinstance(vec, (str, bytes)):
        raise TypeError(
            f"{label} must be an Offset or coordinate sequence, got {type(vec).__name__}."
        )
    items = tuple(vec)
    if len(items) != dim:
        raise ValueError(f"{label} must have length {dim}, got {len(items)}.")
    return sy.ImmutableDenseMatrix(
        [_require_exact_real(v, f"{label}[{i}]") for i, v in enumerate(items)]
    )


def _close_exact_generators(
    norm_gens: Sequence[_NormalizedOp],
    frame: AffineSpace,
    *,
    max_order: int,
) -> tuple[_NormalizedOp, ...]:
    """Close normalized exact generators modulo Z^d, forbidding non-primitive unitary translations."""
    if not norm_gens:
        raise ValueError(
            "MagneticSpaceGroup.from_generators requires at least one generator."
        )
    if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 1:
        raise ValueError(f"max_order must be a positive integer, got {max_order!r}.")

    first = norm_gens[0]
    axes = first.opr.opr.g.axes
    spin = first.opr.opr.g.spin
    has_rot3 = first.rot3 is not None
    for idx, gen in enumerate(norm_gens[1:], start=1):
        if gen.opr.opr.g.axes != axes:
            raise ValueError(
                f"Generator #{idx} axes {gen.opr.opr.g.axes} do not match {axes}."
            )
        if gen.opr.opr.g.spin != spin:
            raise ValueError(
                f"Generator #{idx} spin policy {gen.opr.opr.g.spin!r} does not match {spin!r}."
            )
        if (gen.rot3 is not None) != has_rot3:
            raise ValueError("All generators must store rotation3, or none of them.")

    def _reduce_op(op: _NormalizedOp) -> _NormalizedOp:
        _, frac = _strict_split_cell_and_frac(op.tau_exact)
        opr = _make_opr(op.opr.opr.g, Offset(rep=frac, space=frame))
        return _NormalizedOp(
            opr=MagneticOpr(opr=opr, antiunitary=op.antiunitary),
            r_int=op.r_int,
            tau_exact=frac,
            rot3=op.rot3,
            antiunitary=op.antiunitary,
        )

    reduced_gens: list[_NormalizedOp] = []
    for gen in norm_gens:
        red = _reduce_op(gen)
        reduced_gens.append(red)
        reduced_gens.append(_invert_norm_op(red, frame, reduce_translation=True))

    sig_index = _LinearSignatureIndex()
    stored: list[_NormalizedOp] = []
    queue: deque[_NormalizedOp] = deque()

    def _add(cand: _NormalizedOp) -> None:
        if not cand.antiunitary and _is_linear_identity(cand.r_int, cand.rot3):
            is_int, _ = _strict_is_integer_vector(cand.tau_exact)
            if not is_int:
                _, frac = _strict_split_cell_and_frac(cand.tau_exact)
                raise ValueError(
                    "Non-primitive unitary translation detected during space-group closure: "
                    f"tau={frac.T.tolist()[0]} is not in Z^{frame.dim}. "
                    "MagneticSpaceGroup requires a primitive unitary translation lattice "
                    "(supercell / centered unitary translations are not supported)."
                )
        existing_idx = sig_index.get(cand.r_int, cand.rot3, cand.antiunitary)
        if existing_idx is not None:
            prev = stored[existing_idx]
            diff = sy.ImmutableDenseMatrix(sy.simplify(cand.tau_exact - prev.tau_exact))
            is_int, _ = _strict_is_integer_vector(diff)
            if not is_int:
                _, frac_diff = _strict_split_cell_and_frac(diff)
                raise ValueError(
                    "Non-primitive unitary translation detected during space-group closure: "
                    "two operations share the same linear part and antiunitary flag but "
                    f"differ by non-integer translation {frac_diff.T.tolist()[0]}."
                )
            return
        if len(stored) >= max_order:
            raise ValueError(
                f"Failed to close MagneticSpaceGroup within max_order={max_order}."
            )
        idx_new = len(stored)
        stored.append(cand)
        sig_index.add(cand.r_int, cand.rot3, cand.antiunitary, idx_new)
        queue.append(cand)

    _add(_identity_norm_op(first, frame))
    for g in reduced_gens:
        _add(g)
    while queue:
        cur = queue.popleft()
        for g in reduced_gens:
            _add(_compose_norm_ops(g, cur, frame, reduce_translation=True))
            _add(_compose_norm_ops(cur, g, frame, reduce_translation=True))

    return _order_norm_ops(stored)


@dataclass(frozen=True)
class MagneticSpaceGroup:
    r"""Exact magnetic space group :math:`G / T` (Types ``"I"``, ``"II"``, ``"III"``, ``"IV"``).

    Stores closed exact Seitz representatives :math:`s(g) = (\{R_g \mid \tau_g\}, \epsilon_g)`
    on the primitive unitary affine frame :math:`A` (without supercell wrapping),
    together with precomputed, verified read-only integer tables:

    - ``mul_table[g, h]``: index of :math:`gh` in :math:`G / T`
    - ``inverse_table[g]``: index of :math:`g^{-1}` in :math:`G / T`
    - ``translation_defects[g, h]``: exact integer lattice vector
      :math:`L(g, h) = \tau_g + R_g \tau_h - \tau_{gh} \in \mathbb{Z}^d`
      satisfying :math:`s(g) s(h) = T_{L(g, h)} s(g h)`.
    """

    operations: tuple[MagneticOpr, ...]
    frame: AffineSpace
    lattice: Lattice | None = None
    symbol: str | None = None
    embedding: sy.ImmutableDenseMatrix | None = None

    _group_type: MagneticSpaceGroupType = field(init=False, repr=False, compare=False)
    _identity_index: int = field(init=False, repr=False, compare=False)
    _identity_translation: tuple[int, ...] = field(
        init=False, repr=False, compare=False
    )
    _is_canonical: bool = field(init=False, repr=False, compare=False)
    _time_reversal_index: int | None = field(init=False, repr=False, compare=False)
    _anti_translation_index: int | None = field(init=False, repr=False, compare=False)
    _canonical_anti_translation: Offset[AffineSpace] | None = field(
        init=False, repr=False, compare=False
    )
    _unitary_indices: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _antiunitary_indices: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _r_mats_np: np.ndarray = field(init=False, repr=False, compare=False)
    _direct_matrices: tuple[np.ndarray, ...] = field(
        init=False, repr=False, compare=False
    )
    _translations_exact: tuple[sy.ImmutableDenseMatrix, ...] = field(
        init=False, repr=False, compare=False
    )
    _mul_table: np.ndarray = field(init=False, repr=False, compare=False)
    _inverse_table: np.ndarray = field(init=False, repr=False, compare=False)
    _translation_defects: np.ndarray = field(init=False, repr=False, compare=False)
    _sig_index: _LinearSignatureIndex = field(init=False, repr=False, compare=False)
    _norm_ops: tuple[_NormalizedOp, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.operations:
            raise ValueError("MagneticSpaceGroup requires at least one operation.")
        if isinstance(self.frame, ReciprocalLattice) or not isinstance(
            self.frame, AffineSpace
        ):
            raise TypeError(
                f"frame must be a direct AffineSpace, got {type(self.frame).__name__}."
            )
        basis = _require_exact_matrix(self.frame.basis, "frame.basis")
        if basis.rows != basis.cols or _is_strict_zero(sy.simplify(basis.det())):
            raise ValueError("frame.basis must be square and invertible.")
        if self.lattice is not None:
            if not isinstance(self.lattice, Lattice):
                raise TypeError(
                    f"lattice must be Lattice or None, got {type(self.lattice).__name__}."
                )
            lat_basis = _require_exact_matrix(self.lattice.basis, "lattice.basis")
            if lat_basis.shape != basis.shape or not _is_strict_zero_matrix(
                lat_basis - basis
            ):
                raise ValueError("lattice.basis must match frame.basis exactly.")

        clean_frame = AffineSpace(basis=basis)
        object.__setattr__(self, "frame", clean_frame)
        metric = sy.ImmutableDenseMatrix(sy.simplify(basis.T @ basis))
        dim = clean_frame.dim

        clean_emb: sy.ImmutableDenseMatrix | None = None
        if self.embedding is not None:
            clean_emb = _resolve_exact_embedding(
                self.embedding, (), dim, label="embedding"
            )
            object.__setattr__(self, "embedding", clean_emb)

        norm_list: list[_NormalizedOp] = []
        sig_index = _LinearSignatureIndex()
        axes: tuple[sy.Symbol, ...] | None = None
        spin: str | None = None
        has_rot3: bool | None = None

        for idx, raw_op in enumerate(self.operations):
            if not isinstance(raw_op, MagneticOpr):
                raise TypeError(
                    f"operations[{idx}] must be MagneticOpr, got {type(raw_op).__name__}."
                )
            norm = _normalize_exact_operation(
                raw_op,
                clean_frame,
                basis,
                metric,
                embedding=clean_emb,
                label=f"operations[{idx}]",
            )
            if axes is None:
                axes = norm.opr.opr.g.axes
                spin = norm.opr.opr.g.spin
                has_rot3 = norm.rot3 is not None
                if spin not in {"electron", "trivial"}:
                    raise ValueError(
                        f"spin must be 'electron' or 'trivial', got {spin!r}."
                    )
            else:
                if norm.opr.opr.g.axes != axes:
                    raise ValueError(
                        "All operations in MagneticSpaceGroup must share axes."
                    )
                if norm.opr.opr.g.spin != spin:
                    raise ValueError(
                        "All operations in MagneticSpaceGroup must share spin policy."
                    )
                if (norm.rot3 is not None) != has_rot3:
                    raise ValueError(
                        "All operations must store rotation3, or none of them."
                    )

            if not norm.antiunitary and _is_linear_identity(norm.r_int, norm.rot3):
                is_int, _ = _strict_is_integer_vector(norm.tau_exact)
                if not is_int:
                    _, frac = _strict_split_cell_and_frac(norm.tau_exact)
                    raise ValueError(
                        f"operations[{idx}] is a non-primitive unitary translation "
                        f"tau={frac.T.tolist()[0]} (not in Z^{dim})."
                    )

            prev_idx = sig_index.get(norm.r_int, norm.rot3, norm.antiunitary)
            if prev_idx is not None:
                diff = sy.ImmutableDenseMatrix(
                    sy.simplify(norm.tau_exact - norm_list[prev_idx].tau_exact)
                )
                is_int, _ = _strict_is_integer_vector(diff)
                if not is_int:
                    _, frac_d = _strict_split_cell_and_frac(diff)
                    raise ValueError(
                        f"operations[{idx}] and operations[{prev_idx}] share linear part and "
                        f"antiunitary flag with non-integer translation difference "
                        f"{frac_d.T.tolist()[0]} (non-primitive unitary translation)."
                    )
                raise ValueError(
                    f"Duplicate factor-group element at operations[{idx}] (matches operations[{prev_idx}])."
                )
            sig_index.add(norm.r_int, norm.rot3, norm.antiunitary, idx)
            norm_list.append(norm)

        norm_tuple = tuple(norm_list)
        object.__setattr__(self, "operations", tuple(n.opr for n in norm_tuple))
        order = len(norm_tuple)

        # Locate unitary identity.
        id_candidates = [
            i
            for i, n in enumerate(norm_tuple)
            if not n.antiunitary and _is_linear_identity(n.r_int, n.rot3)
        ]
        if len(id_candidates) != 1:
            raise ValueError(
                "MagneticSpaceGroup must contain exactly one unitary identity representative."
            )
        ident_idx = id_candidates[0]

        # Build exact multiplication table, inverse table, and integer translation defects L(g, h).
        mul_table = np.empty((order, order), dtype=np.int64)
        inverse_table = np.full((order,), -1, dtype=np.int64)
        defects = np.empty((order, order, dim), dtype=np.int64)

        for g in range(order):
            ng = norm_tuple[g]
            inv_g = _invert_norm_op(ng, clean_frame, reduce_translation=False)
            inv_idx = sig_index.get(inv_g.r_int, inv_g.rot3, inv_g.antiunitary)
            if inv_idx is None:
                raise ValueError(
                    f"MagneticSpaceGroup is not closed under inverses (missing inverse of element #{g})."
                )
            inv_diff = sy.ImmutableDenseMatrix(
                sy.simplify(inv_g.tau_exact - norm_tuple[inv_idx].tau_exact)
            )
            inv_ok, _ = _strict_is_integer_vector(inv_diff)
            if not inv_ok:
                _, frac_d = _strict_split_cell_and_frac(inv_diff)
                raise ValueError(
                    f"Inverse of element #{g} yields non-integer translation residual "
                    f"{frac_d.T.tolist()[0]} (non-primitive unitary translation)."
                )
            inverse_table[g] = inv_idx

            for h in range(order):
                nh = norm_tuple[h]
                prod = _compose_norm_ops(ng, nh, clean_frame, reduce_translation=False)
                gh = sig_index.get(prod.r_int, prod.rot3, prod.antiunitary)
                if gh is None:
                    raise ValueError(
                        f"MagneticSpaceGroup is not closed under composition for pair ({g}, {h})."
                    )
                l_sy = sy.ImmutableDenseMatrix(
                    sy.simplify(prod.tau_exact - norm_tuple[gh].tau_exact)
                )
                l_ok, l_ints = _strict_is_integer_vector(l_sy)
                if not l_ok:
                    _, frac_l = _strict_split_cell_and_frac(l_sy)
                    raise ValueError(
                        f"Composition ({g}, {h}) yields non-integer translation defect "
                        f"{frac_l.T.tolist()[0]} (non-primitive unitary translation)."
                    )
                mul_table[g, h] = gh
                for ax in range(dim):
                    defects[g, h, ax] = _check_int64(l_ints[ax], f"L({g},{h})[{ax}]")

        # Validate index-1 or index-2 unitary subgroup and classify Types I-IV.
        u_indices = tuple(i for i, n in enumerate(norm_tuple) if not n.antiunitary)
        a_indices = tuple(i for i, n in enumerate(norm_tuple) if n.antiunitary)
        if len(a_indices) not in (0, len(u_indices)):
            raise ValueError(
                "Unitary subgroup must have index 1 or 2 in MagneticSpaceGroup "
                f"(got {len(u_indices)} unitary, {len(a_indices)} antiunitary)."
            )

        anti_lin_ids = [
            i
            for i in a_indices
            if _is_linear_identity(norm_tuple[i].r_int, norm_tuple[i].rot3)
        ]
        if len(anti_lin_ids) > 1:
            raise ValueError("Multiple linear-identity antiunitary elements detected.")

        tr_idx: int | None = None
        anti_t_idx: int | None = None
        group_type: MagneticSpaceGroupType

        if not a_indices:
            group_type = "I"
        elif len(anti_lin_ids) == 1:
            idx0 = anti_lin_ids[0]
            tau0 = norm_tuple[idx0].tau_exact
            is_int0, _ = _strict_is_integer_vector(tau0)
            if is_int0:
                group_type = "II"
                tr_idx = idx0
            else:
                # Verify 2 t_0 in Z^d and (R_h - I) t_0 in Z^d for all unitary h.
                two_ok, _ = _strict_is_integer_vector(
                    sy.ImmutableDenseMatrix(sy.simplify(2 * tau0))
                )
                if not two_ok:
                    raise ValueError(
                        f"Type-IV anti-translation {tau0.T.tolist()[0]} does not satisfy 2 t_0 in Z^{dim}."
                    )
                for h_i in u_indices:
                    r_h = norm_tuple[h_i].opr.opr.g.irrep
                    comm_t = sy.ImmutableDenseMatrix(
                        sy.simplify((r_h - sy.eye(dim)) @ tau0)
                    )
                    c_ok, _ = _strict_is_integer_vector(comm_t)
                    if not c_ok:
                        raise ValueError(
                            f"Type-IV anti-translation {tau0.T.tolist()[0]} is not invariant "
                            f"mod Z^{dim} under unitary element #{h_i}."
                        )
                group_type = "IV"
                anti_t_idx = idx0
        else:
            # Verify unitary and antiunitary linear parts are disjoint for Type III.
            for a_i in a_indices:
                na = norm_tuple[a_i]
                if sig_index.get(na.r_int, na.rot3, False) is not None:
                    raise ValueError(
                        f"Type-III group has overlapping linear part at antiunitary element #{a_i}."
                    )
            group_type = "III"

        r_mats_np = np.empty((order, dim, dim), dtype=np.int64)
        direct_list: list[np.ndarray] = []
        for g, n in enumerate(norm_tuple):
            arr = np.array(
                [[_check_int64(v, f"R[{g}]") for v in row] for row in n.r_int],
                dtype=np.int64,
            )
            arr.setflags(write=False)
            direct_list.append(arr)
            r_mats_np[g] = arr

        r_mats_np.setflags(write=False)
        mul_table.setflags(write=False)
        inverse_table.setflags(write=False)
        defects.setflags(write=False)

        # Exhaustively verify integer associativity L(g,h) + L(gh,l) == R_g L(h,l) + L(g,hl).
        _verify_integer_associativity(
            mul_table, inverse_table, defects, r_mats_np, ident_idx
        )

        ok_id_tau, id_tau_ints = _strict_is_integer_vector(
            norm_tuple[ident_idx].tau_exact
        )
        if not ok_id_tau:
            raise ValueError(
                "Identity representative translation must be an exact integer vector."
            )
        is_can = all(
            all(c == 0 for c in _strict_split_cell_and_frac(n.tau_exact)[0])
            for n in norm_tuple
        )
        can_anti_t: Offset[AffineSpace] | None = None
        if anti_t_idx is not None:
            _, frac_t0 = _strict_split_cell_and_frac(norm_tuple[anti_t_idx].tau_exact)
            can_anti_t = Offset(rep=frac_t0, space=clean_frame)

        object.__setattr__(self, "_group_type", group_type)
        object.__setattr__(self, "_identity_index", ident_idx)
        object.__setattr__(self, "_identity_translation", id_tau_ints)
        object.__setattr__(self, "_is_canonical", is_can)
        object.__setattr__(self, "_time_reversal_index", tr_idx)
        object.__setattr__(self, "_anti_translation_index", anti_t_idx)
        object.__setattr__(self, "_canonical_anti_translation", can_anti_t)
        object.__setattr__(self, "_unitary_indices", u_indices)
        object.__setattr__(self, "_antiunitary_indices", a_indices)
        object.__setattr__(self, "_r_mats_np", r_mats_np)
        object.__setattr__(self, "_direct_matrices", tuple(direct_list))
        object.__setattr__(
            self, "_translations_exact", tuple(n.tau_exact for n in norm_tuple)
        )
        object.__setattr__(self, "_mul_table", mul_table)
        object.__setattr__(self, "_inverse_table", inverse_table)
        object.__setattr__(self, "_translation_defects", defects)
        object.__setattr__(self, "_sig_index", sig_index)
        object.__setattr__(self, "_norm_ops", norm_tuple)

    # ------------------------------------------------------------------
    # Properties and read-only integer tables
    # ------------------------------------------------------------------

    @property
    def order(self) -> int:
        return len(self.operations)

    @property
    def dim(self) -> int:
        return self.frame.dim

    @property
    def axes(self) -> tuple[sy.Symbol, ...]:
        return self.operations[0].opr.g.axes

    @property
    def spin(self) -> str:
        return self.operations[0].opr.g.spin

    @property
    def group_type(self) -> MagneticSpaceGroupType:
        return self._group_type

    @property
    def identity_index(self) -> int:
        return self._identity_index

    @property
    def unitary_indices(self) -> tuple[int, ...]:
        return self._unitary_indices

    @property
    def antiunitary_indices(self) -> tuple[int, ...]:
        return self._antiunitary_indices

    @property
    def unitary_subgroup(self) -> tuple[MagneticOpr, ...]:
        return tuple(self.operations[i] for i in self._unitary_indices)

    @property
    def antiunitary_coset(self) -> tuple[MagneticOpr, ...]:
        return tuple(self.operations[i] for i in self._antiunitary_indices)

    @property
    def contains_time_reversal(self) -> bool:
        """True iff pure time reversal ``({I | 0}, antiunitary=True)`` (mod Z^d) is in the group (Type II)."""
        return self._time_reversal_index is not None

    @property
    def time_reversal_index(self) -> int | None:
        return self._time_reversal_index

    @property
    def anti_translation_index(self) -> int | None:
        return self._anti_translation_index

    @property
    def identity_translation(self) -> tuple[int, ...]:
        """Exact integer translation ``tau_e in Z^d`` of the stored identity representative."""
        return self._identity_translation

    @property
    def is_canonical(self) -> bool:
        """True iff every stored representative translation lies strictly in ``[0, 1)^d``."""
        return self._is_canonical

    @property
    def anti_translation(self) -> Offset[AffineSpace] | None:
        """Return the stored anti-translation representative for Type-IV groups, else ``None``."""
        if self._anti_translation_index is None:
            return None
        return self.operations[self._anti_translation_index].opr.offset

    @property
    def canonical_anti_translation(self) -> Offset[AffineSpace] | None:
        """Return the unique canonical fractional anti-translation ``t_0 mod Z^d`` in ``[0, 1)^d`` for Type-IV groups."""
        return self._canonical_anti_translation

    @property
    def direct_matrices(self) -> tuple[np.ndarray, ...]:
        """Read-only ``(d, d)`` ``int64`` direct-coordinate matrices ``R_g in GL(d, Z)``."""
        return self._direct_matrices

    @property
    def translations_exact(self) -> tuple[sy.ImmutableDenseMatrix, ...]:
        """Exact SymPy column vectors ``tau_g`` in the primitive direct basis."""
        return self._translations_exact

    @property
    def mul_table(self) -> np.ndarray:
        """Read-only ``(order, order)`` ``int64`` multiplication table for ``G / T``."""
        return self._mul_table

    @property
    def inverse_table(self) -> np.ndarray:
        """Read-only ``(order,)`` ``int64`` inverse lookup table for ``G / T``."""
        return self._inverse_table

    @property
    def translation_defects(self) -> np.ndarray:
        r"""Read-only ``(order, order, d)`` ``int64`` defect table :math:`L(g, h) \in \mathbb{Z}^d`.

        Satisfies :math:`s(g) s(h) = T_{L(g, h)} s(g h)`.
        """
        return self._translation_defects

    # ------------------------------------------------------------------
    # Group algebra, verification, and geometric transforms
    # ------------------------------------------------------------------

    def verify_translation_associativity(self) -> None:
        """Re-verify exact group axioms and ``L(g,h) + L(gh,l) == R_g L(h,l) + L(g,hl)``."""
        _verify_integer_associativity(
            self._mul_table,
            self._inverse_table,
            self._translation_defects,
            self._r_mats_np,
            self._identity_index,
        )

    def _validate_index(self, idx: int, name: str = "index") -> int:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"{name} must be an int, got {type(idx).__name__}.")
        n = self.order
        resolved = idx if idx >= 0 else idx + n
        if resolved < 0 or resolved >= n:
            raise IndexError(f"{name} {idx} out of range for group order {n}.")
        return resolved

    def multiply(self, g: int, h: int) -> tuple[int, tuple[int, ...]]:
        """Return ``(gh, L(g, h))`` such that ``s(g) s(h) = T_{L(g, h)} s(gh)``."""
        gi = self._validate_index(g, "g")
        hi = self._validate_index(h, "h")
        gh = int(self._mul_table[gi, hi])
        defect = tuple(int(v) for v in self._translation_defects[gi, hi])
        return gh, defect

    def inverse(self, g: int) -> tuple[int, tuple[int, ...]]:
        """Return ``(g_inv, L_inv)`` such that ``s(g)^{-1} = T_{L_inv} s(g_inv)``."""
        gi = self._validate_index(g, "g")
        g_inv = int(self._inverse_table[gi])
        ok_e, tau_e = _strict_is_integer_vector(
            self._translations_exact[self._identity_index]
        )
        if not ok_e:
            raise ValueError("Internal error: identity translation is not integer.")
        l_g_ginv = self._translation_defects[gi, g_inv]
        r_inv = self._r_mats_np[g_inv]
        rhs = [int(l_g_ginv[j]) + tau_e[j] for j in range(self.dim)]
        l_inv = tuple(
            -sum(int(r_inv[i, j]) * rhs[j] for j in range(self.dim))
            for i in range(self.dim)
        )
        return g_inv, l_inv

    def index_of(
        self,
        op: MagneticOpr | PointGroupOpr,
        *,
        modulo_lattice: bool = True,
    ) -> int:
        """Return the element index of ``op`` in ``G / T`` (exact match)."""
        basis = self.frame.basis
        metric = sy.ImmutableDenseMatrix(sy.simplify(basis.T @ basis))
        norm = _normalize_exact_operation(
            op, self.frame, basis, metric, embedding=self.embedding, label="op"
        )
        if norm.opr.opr.g.axes != self.axes or norm.opr.opr.g.spin != self.spin:
            raise KeyError(
                "Operation axes or spin policy do not match this MagneticSpaceGroup."
            )
        idx = self._sig_index.get(norm.r_int, norm.rot3, norm.antiunitary)
        if idx is None:
            raise KeyError(
                f"Operation {op} does not belong to this MagneticSpaceGroup."
            )
        diff = sy.ImmutableDenseMatrix(
            sy.simplify(norm.tau_exact - self._translations_exact[idx])
        )
        if modulo_lattice:
            ok, _ = _strict_is_integer_vector(diff)
            if not ok:
                raise KeyError(
                    f"Operation {op} matches linear part #{idx} but differs in translation "
                    f"modulo Z^{self.dim}."
                )
        else:
            if not _is_strict_zero_matrix(diff):
                raise KeyError(
                    f"Operation {op} matches coset #{idx} modulo Z^{self.dim} "
                    "but does not equal the stored representative translation."
                )
        return idx

    def canonicalize(self) -> "MagneticSpaceGroup":
        """Return a copy with every translation reduced exactly into ``[0, 1)^d``."""
        new_ops: list[MagneticOpr] = []
        for n in self._norm_ops:
            _, frac = _strict_split_cell_and_frac(n.tau_exact)
            opr = _make_opr(n.opr.opr.g, Offset(rep=frac, space=self.frame))
            new_ops.append(MagneticOpr(opr=opr, antiunitary=n.antiunitary))
        return MagneticSpaceGroup(
            operations=tuple(new_ops),
            frame=self.frame,
            lattice=self.lattice,
            symbol=self.symbol,
            embedding=self.embedding,
        )

    def shift_origin(
        self,
        shift: Offset[Any] | sy.MatrixBase | Sequence[Any],
        *,
        canonicalize: bool = False,
    ) -> "MagneticSpaceGroup":
        r"""Shift the real-space origin by ``shift`` (:math:`r' = r - s`).

        Updates every translation exactly as :math:`\tau'_g = \tau_g + (R_g - I) s`
        without floating-point snapping. When ``canonicalize=False`` (default),
        ``translation_defects`` :math:`L(g, h)` remain identically unchanged;
        when ``canonicalize=True``, representatives are reduced into ``[0, 1)^d``
        (modifying :math:`L(g, h)` only by an exact integer 2-coboundary).
        """
        s_vec = _parse_exact_vector_in_frame(
            shift, self.frame, self.frame.basis, label="shift"
        )
        eye = sy.eye(self.dim)
        shifted_ops: list[MagneticOpr] = []
        for n in self._norm_ops:
            r_sy = n.opr.opr.g.irrep
            tau_new = sy.ImmutableDenseMatrix(
                sy.simplify(n.tau_exact + (r_sy - eye) @ s_vec)
            )
            if canonicalize:
                _, tau_new = _strict_split_cell_and_frac(tau_new)
            opr = _make_opr(n.opr.opr.g, Offset(rep=tau_new, space=self.frame))
            shifted_ops.append(MagneticOpr(opr=opr, antiunitary=n.antiunitary))
        return MagneticSpaceGroup(
            operations=tuple(shifted_ops),
            frame=self.frame,
            lattice=self.lattice,
            symbol=self.symbol,
            embedding=self.embedding,
        )

    def has_common_fixpoint(
        self, center: Offset[Any] | sy.MatrixBase | Sequence[Any]
    ) -> bool:
        r"""Return True iff every operation obeys :math:`\tau_g - (I - R_g) c \in \mathbb{Z}^d`."""
        c_vec = _parse_exact_vector_in_frame(
            center, self.frame, self.frame.basis, label="center"
        )
        eye = sy.eye(self.dim)
        for n in self._norm_ops:
            r_sy = n.opr.opr.g.irrep
            delta = sy.ImmutableDenseMatrix(
                sy.simplify(n.tau_exact - (eye - r_sy) @ c_vec)
            )
            ok, _ = _strict_is_integer_vector(delta)
            if not ok:
                return False
        return True

    def to_placed_point_group(
        self,
        center: Offset[Any],
        *,
        canonicalize: bool = False,
    ) -> PlacedMagneticPointGroup:
        """Convert a symmorphic group with common fixpoint ``center`` to :class:`PlacedMagneticPointGroup`."""
        if not isinstance(center, Offset):
            raise TypeError(f"center must be an Offset, got {type(center).__name__}.")
        if not self.has_common_fixpoint(center):
            raise ValueError(
                "MagneticSpaceGroup does not have a common fixpoint at the given center "
                "(contains glides, screws, anti-translations, or incompatible centers)."
            )
        # Validate exactness of center before delegating.
        _parse_exact_vector_in_frame(
            center, self.frame, self.frame.basis, label="center"
        )
        if self.lattice is not None:
            return PlacedMagneticPointGroup.from_seitz(
                self.operations,
                center=center,
                lattice=self.lattice,
                canonicalize=canonicalize,
                symbol=self.symbol,
                max_order=max(512, self.order),
            )
        # Without a Lattice, PlacedMagneticPointGroup enforces exact tau == (I - R) c.
        c_vec = _parse_exact_vector_in_frame(
            center, self.frame, self.frame.basis, label="center"
        )
        c_frame = Offset(rep=c_vec, space=self.frame)
        pg = self.magnetic_point_group()
        if canonicalize:
            return pg.fixpoint_at(c_frame)
        eye = sy.eye(self.dim)
        for idx, n in enumerate(self._norm_ops):
            delta = sy.ImmutableDenseMatrix(
                sy.simplify(n.tau_exact - (eye - n.opr.opr.g.irrep) @ c_vec)
            )
            if not _is_strict_zero_matrix(delta):
                raise ValueError(
                    f"Operation #{idx} matches fixpoint at center only modulo Z^{self.dim} "
                    f"(residual={delta.T.tolist()[0]}); without a Lattice, pass canonicalize=True "
                    "or attach a Lattice to MagneticSpaceGroup."
                )
        return PlacedMagneticPointGroup(
            group=pg,
            center=center,
            operations=self.operations,
            lattice=None,
        )

    def magnetic_point_group(self) -> MagneticPointGroup:
        """Return the underlying abstract :class:`MagneticPointGroup` (forgetting translations).

        Note: Type-IV magnetic space groups project onto a Type-II (grey)
        magnetic point group because the anti-translation ``{I | t_0}'`` has
        trivial linear part ``(I, antiunitary=True)``.
        """
        basis = self.frame.basis
        basis_inv = sy.ImmutableDenseMatrix(sy.simplify(basis.inv()))
        elems: list[MagneticPointElement] = []
        for n in self._norm_ops:
            r_cart = sy.ImmutableDenseMatrix(
                sy.simplify(basis @ n.opr.opr.g.irrep @ basis_inv)
            )
            pg_elem = PointGroupElement(
                irrep=r_cart,
                axes=self.axes,
                rotation3=n.rot3,
                spin=self.spin,
            )
            elems.append(
                MagneticPointElement(element=pg_elem, antiunitary=n.antiunitary)
            )
        return MagneticPointGroup(
            elements=tuple(elems),
            axes=self.axes,
            spin=self.spin,
            symbol=None,
        )

    def unitary_point_group(self) -> FinitePointGroup:
        """Return the unitary point group :math:`P(H)` as a :class:`FinitePointGroup`."""
        return self.magnetic_point_group().unitary_point_group()

    def unitary_space_group(self) -> "MagneticSpaceGroup":
        """Return the index-1 or index-2 Type-I unitary subgroup :math:`H / T`."""
        if self._group_type == "I":
            return self
        return MagneticSpaceGroup(
            operations=self.unitary_subgroup,
            frame=self.frame,
            lattice=self.lattice,
            symbol=None,
            embedding=self.embedding,
        )

    def bind(
        self,
        momentum_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: HilbertSpace,
        *,
        tr_unitary: Tensor[Any] | None = None,
        check_tr: bool = True,
        tr_tol: float | None = None,
        canonicalize_section: bool = True,
        device: Device | None = None,
    ) -> BoundMagneticAction:
        """Bind this magnetic space group to a momentum mesh and orbital Hilbert space.

        By default (``canonicalize_section=True``), binds using the canonical
        ``[0, 1)^d`` section so ``U_e(q) == I`` and ``Omega(e, g; q) == 1`` while
        recording the exact integer gauge shifts ``n_g = tau_raw - tau_canon`` on
        the returned :class:`~qten.pointgroups.magnetic.BoundMagneticAction`.
        Pass ``canonicalize_section=False`` to bind raw non-canonical
        representatives verbatim (which may yield ``U_e(q) != I`` when
        ``identity_translation != 0``).
        """
        from .action import bind_symmetry

        return bind_symmetry(
            self,
            momentum_space,
            orbital_space,
            tr_unitary=tr_unitary,
            check_tr=check_tr,
            tr_tol=tr_tol,
            canonicalize_section=canonicalize_section,
            device=device,
        )

    # ------------------------------------------------------------------
    # Exact constructors (Types I-IV, generators, operations, placed PG)
    # ------------------------------------------------------------------

    @classmethod
    def from_generators(
        cls,
        lattice: Lattice | AffineSpace,
        generators: Sequence[MagneticOpr | PointGroupOpr],
        *,
        symbol: str | None = None,
        max_order: int = 512,
        embedding: sy.MatrixBase | None = None,
    ) -> "MagneticSpaceGroup":
        """Close exact Seitz generators modulo the primitive unitary lattice ``Z^d``.

        Representatives are stored with exact translations reduced into ``[0, 1)^d``,
        ordered with the unitary identity first, remaining unitary elements next,
        and the antiunitary coset last. Raises ``ValueError`` if any floating-point
        value is present or if closure generates a non-primitive unitary translation.
        """
        frame, lat, basis, metric = _require_exact_direct_space(lattice)
        clean_emb = (
            _resolve_exact_embedding(embedding, (), frame.dim, label="embedding")
            if embedding is not None
            else None
        )
        gen_seq = tuple(generators)
        if not gen_seq:
            raise ValueError(
                "MagneticSpaceGroup.from_generators requires at least one generator."
            )
        norm_gens = tuple(
            _normalize_exact_operation(
                g, frame, basis, metric, embedding=clean_emb, label=f"generators[{i}]"
            )
            for i, g in enumerate(gen_seq)
        )
        closed = _close_exact_generators(norm_gens, frame, max_order=max_order)
        return cls(
            operations=tuple(n.opr for n in closed),
            frame=frame,
            lattice=lat,
            symbol=symbol,
            embedding=clean_emb,
        )

    @classmethod
    def from_operations(
        cls,
        lattice: Lattice | AffineSpace,
        operations: Sequence[MagneticOpr | PointGroupOpr],
        *,
        canonicalize: bool = False,
        symbol: str | None = None,
        embedding: sy.MatrixBase | None = None,
    ) -> "MagneticSpaceGroup":
        """Build a :class:`MagneticSpaceGroup` from an already-closed list of exact representatives.

        When ``canonicalize=False`` (default), caller translations are preserved
        verbatim (allowing non-``[0, 1)^d`` sections such as explicit fixpoint
        representatives). When ``canonicalize=True``, translations are reduced
        exactly into ``[0, 1)^d``.
        """
        frame, lat, basis, metric = _require_exact_direct_space(lattice)
        clean_emb = (
            _resolve_exact_embedding(embedding, (), frame.dim, label="embedding")
            if embedding is not None
            else None
        )
        op_seq = tuple(operations)
        if not op_seq:
            raise ValueError(
                "MagneticSpaceGroup.from_operations requires at least one operation."
            )
        norm_ops = [
            _normalize_exact_operation(
                op, frame, basis, metric, embedding=clean_emb, label=f"operations[{i}]"
            )
            for i, op in enumerate(op_seq)
        ]
        if canonicalize:
            reduced: list[_NormalizedOp] = []
            for n in norm_ops:
                _, frac = _strict_split_cell_and_frac(n.tau_exact)
                opr = _make_opr(n.opr.opr.g, Offset(rep=frac, space=frame))
                reduced.append(
                    _NormalizedOp(
                        opr=MagneticOpr(opr=opr, antiunitary=n.antiunitary),
                        r_int=n.r_int,
                        tau_exact=frac,
                        rot3=n.rot3,
                        antiunitary=n.antiunitary,
                    )
                )
            norm_ops = reduced
        ordered = _order_norm_ops(norm_ops)
        return cls(
            operations=tuple(n.opr for n in ordered),
            frame=frame,
            lattice=lat,
            symbol=symbol,
            embedding=clean_emb,
        )

    @classmethod
    def from_placed_point_group(
        cls,
        placed: PlacedMagneticPointGroup,
        *,
        lattice: Lattice | AffineSpace | None = None,
        canonicalize: bool = False,
        symbol: str | None = None,
        embedding: sy.MatrixBase | None = None,
    ) -> "MagneticSpaceGroup":
        """Promote a symmorphic :class:`PlacedMagneticPointGroup` to a :class:`MagneticSpaceGroup`."""
        if not isinstance(placed, PlacedMagneticPointGroup):
            raise TypeError(
                f"placed must be PlacedMagneticPointGroup, got {type(placed).__name__}."
            )
        target_space: Lattice | AffineSpace
        if lattice is not None:
            target_space = lattice
        elif placed.lattice is not None:
            target_space = placed.lattice
        else:
            target_space = placed.center.space
        return cls.from_operations(
            target_space,
            placed.operations,
            canonicalize=canonicalize,
            symbol=placed.group.symbol if symbol is None else symbol,
            embedding=embedding,
        )

    @classmethod
    def type_i(
        cls,
        lattice: Lattice | AffineSpace,
        generators: SpaceGroup
        | "MagneticSpaceGroup"
        | Sequence[MagneticOpr | PointGroupOpr],
        *,
        symbol: str | None = None,
        max_order: int = 512,
        embedding: sy.MatrixBase | None = None,
    ) -> "MagneticSpaceGroup":
        """Construct a Type-I (unitary Fedorov) exact magnetic space group."""
        frame, _lat, _basis, _metric = _require_exact_direct_space(lattice)
        unitary_ops = _extract_unitary_seitz(generators, frame)
        eff_emb = (
            embedding
            if embedding is not None
            else (
                generators.embedding
                if isinstance(generators, MagneticSpaceGroup)
                else None
            )
        )
        mg = cls.from_generators(
            lattice, unitary_ops, symbol=symbol, max_order=max_order, embedding=eff_emb
        )
        if mg.group_type != "I":
            raise ValueError(
                f"Expected Type-I magnetic space group, got Type {mg.group_type!r}."
            )
        return mg

    @classmethod
    def type_ii(
        cls,
        lattice: Lattice | AffineSpace,
        unitary_generators: SpaceGroup
        | "MagneticSpaceGroup"
        | Sequence[MagneticOpr | PointGroupOpr],
        *,
        symbol: str | None = None,
        max_order: int = 512,
        embedding: sy.MatrixBase | None = None,
    ) -> "MagneticSpaceGroup":
        """Construct a Type-II (grey) exact magnetic space group :math:`H \\cup \\Theta H`."""
        h_group = cls.type_i(
            lattice, unitary_generators, max_order=max_order, embedding=embedding
        )
        ident = _identity_norm_op(h_group._norm_ops[0], h_group.frame)
        tr_op = MagneticOpr(opr=ident.opr.opr, antiunitary=True)
        mg = cls.from_generators(
            lattice,
            (*h_group.operations, tr_op),
            symbol=symbol,
            max_order=max_order,
            embedding=h_group.embedding,
        )
        if mg.group_type != "II" or mg.order != 2 * h_group.order:
            raise ValueError(
                f"Failed to construct Type-II magnetic space group "
                f"(|H/T|={h_group.order}, |G/T|={mg.order}, type={mg.group_type!r})."
            )
        return mg

    @classmethod
    def type_iii(
        cls,
        lattice: Lattice | AffineSpace,
        unitary_generators: SpaceGroup
        | "MagneticSpaceGroup"
        | Sequence[MagneticOpr | PointGroupOpr],
        antiunitary_generator: MagneticOpr | PointGroupOpr,
        *,
        symbol: str | None = None,
        max_order: int = 512,
        embedding: sy.MatrixBase | None = None,
    ) -> "MagneticSpaceGroup":
        """Construct a Type-III exact magnetic space group with index-2 unitary subgroup ``H``."""
        frame, _lat, basis, metric = _require_exact_direct_space(lattice)
        h_group = cls.type_i(
            lattice, unitary_generators, max_order=max_order, embedding=embedding
        )

        if isinstance(antiunitary_generator, MagneticOpr):
            if not antiunitary_generator.antiunitary:
                raise ValueError(
                    "antiunitary_generator must have antiunitary=True when passed as MagneticOpr."
                )
            a0_raw = antiunitary_generator
        elif isinstance(antiunitary_generator, PointGroupOpr):
            a0_raw = MagneticOpr(opr=antiunitary_generator, antiunitary=True)
        else:
            raise TypeError(
                "antiunitary_generator must be MagneticOpr or PointGroupOpr, "
                f"got {type(antiunitary_generator).__name__}."
            )

        a0_norm = _normalize_exact_operation(
            a0_raw,
            frame,
            basis,
            metric,
            embedding=h_group.embedding,
            label="antiunitary_generator",
        )
        if h_group._sig_index.get(a0_norm.r_int, a0_norm.rot3, False) is not None:
            raise ValueError(
                "antiunitary_generator's linear part already belongs to the unitary subgroup; "
                "use MagneticSpaceGroup.type_ii or MagneticSpaceGroup.type_iv instead."
            )

        mg = cls.from_generators(
            lattice,
            (*h_group.operations, a0_norm.opr),
            symbol=symbol,
            max_order=max_order,
            embedding=h_group.embedding,
        )
        if mg.group_type != "III" or mg.order != 2 * h_group.order:
            raise ValueError(
                "unitary_generators and antiunitary_generator do not generate a Type-III "
                f"index-2 magnetic space group (|H/T|={h_group.order}, |G/T|={mg.order}, "
                f"type={mg.group_type!r})."
            )
        return mg

    @classmethod
    def type_iv(
        cls,
        lattice: Lattice | AffineSpace,
        unitary_generators: SpaceGroup
        | "MagneticSpaceGroup"
        | Sequence[MagneticOpr | PointGroupOpr],
        anti_translation: Offset[Any] | sy.MatrixBase | Sequence[Any],
        *,
        symbol: str | None = None,
        max_order: int = 512,
        embedding: sy.MatrixBase | None = None,
    ) -> "MagneticSpaceGroup":
        r"""Construct a Type-IV exact magnetic space group :math:`H \cup \{I \mid t_0\}' H`.

        Enforces the primitive-lattice anti-translation axioms:
        :math:`t_0 \notin \mathbb{Z}^d`, :math:`2 t_0 \in \mathbb{Z}^d`, and
        :math:`(R_h - I) t_0 \in \mathbb{Z}^d` for every :math:`h \in H / T`.
        """
        frame, _lat, basis, _metric = _require_exact_direct_space(lattice)
        h_group = cls.type_i(
            lattice, unitary_generators, max_order=max_order, embedding=embedding
        )
        t0_vec = _parse_exact_vector_in_frame(
            anti_translation, frame, basis, label="anti_translation"
        )

        is_int, _ = _strict_is_integer_vector(t0_vec)
        if is_int:
            raise ValueError(
                f"anti_translation {t0_vec.T.tolist()[0]} is an integer lattice vector; "
                "use MagneticSpaceGroup.type_ii for pure time reversal."
            )
        two_ok, _ = _strict_is_integer_vector(
            sy.ImmutableDenseMatrix(sy.simplify(2 * t0_vec))
        )
        if not two_ok:
            raise ValueError(
                f"anti_translation {t0_vec.T.tolist()[0]} violates 2 t_0 in Z^{frame.dim}; "
                "its square would generate a non-primitive unitary translation."
            )
        eye = sy.eye(frame.dim)
        for idx, n in enumerate(h_group._norm_ops):
            r_h = n.opr.opr.g.irrep
            comm = sy.ImmutableDenseMatrix(sy.simplify((r_h - eye) @ t0_vec))
            comm_ok, _ = _strict_is_integer_vector(comm)
            if not comm_ok:
                raise ValueError(
                    f"anti_translation {t0_vec.T.tolist()[0]} is incompatible with unitary "
                    f"element #{idx} ((R_h - I) t_0 = {comm.T.tolist()[0]} not in Z^{frame.dim})."
                )

        _, t0_frac = _strict_split_cell_and_frac(t0_vec)
        ident = _identity_norm_op(h_group._norm_ops[0], frame)
        a0_opr = _make_opr(ident.opr.opr.g, Offset(rep=t0_frac, space=frame))
        a0 = MagneticOpr(opr=a0_opr, antiunitary=True)

        mg = cls.from_generators(
            lattice,
            (*h_group.operations, a0),
            symbol=symbol,
            max_order=max_order,
            embedding=h_group.embedding,
        )
        if mg.group_type != "IV" or mg.order != 2 * h_group.order:
            raise ValueError(
                f"Failed to construct Type-IV magnetic space group "
                f"(|H/T|={h_group.order}, |G/T|={mg.order}, type={mg.group_type!r})."
            )
        return mg

    # ------------------------------------------------------------------
    # Explicit opt-in numeric import with approximation error reporting
    # ------------------------------------------------------------------

    @classmethod
    def from_numeric(
        cls,
        lattice: Lattice | AffineSpace,
        operations: Sequence[
            MagneticOpr | PointGroupOpr | tuple[Any, Any] | tuple[Any, Any, bool]
        ],
        *,
        coordinate_system: Literal["direct", "cartesian"] = "direct",
        matrix_tol: float = 1e-6,
        translation_tol: float = 1e-6,
        orthogonality_tol: float = 1e-6,
        max_denominator: int = 24,
        axes: tuple[sy.Symbol, ...] | None = None,
        rotation3: Sequence[Any] | None = None,
        spin: str = "electron",
        symbol: str | None = None,
        max_order: int = 512,
        close_generators: bool = True,
        embedding: sy.MatrixBase | None = None,
    ) -> tuple["MagneticSpaceGroup", NumericImportReport]:
        """Explicitly import approximate numeric symmetry operations into an exact group.

        Snaps each linear matrix to an exact unimodular integer direct matrix
        ``R_dir in GL(d, Z)`` and rationalizes each direct translation coordinate
        using ``Fraction.limit_denominator(max_denominator)``, rejecting any
        entry whose error exceeds ``matrix_tol``, ``translation_tol``, or
        ``orthogonality_tol``. The exact group is then validated through the
        strict symbolic constructor (including Euclidean metric invariance,
        primitive-lattice enforcement, and integer ``L(g, h)`` associativity).

        Parameters
        ----------
        lattice : Lattice | AffineSpace
            Exact direct primitive lattice or affine frame.
        operations : Sequence[MagneticOpr | PointGroupOpr | tuple[R, tau] | tuple[R, tau, antiunitary]]
            Numeric Seitz operations. Raw tuples are interpreted in
            ``coordinate_system`` (``"direct"`` fractional or ``"cartesian"``).
            ``MagneticOpr`` / ``PointGroupOpr`` entries (which may contain
            ``sympy.Float``) use their attached coordinate space.
        coordinate_system : {"direct", "cartesian"}, default "direct"
            Coordinate convention for raw ``(R, tau[, antiunitary])`` tuples.
        matrix_tol : float, default 1e-6
            Maximum allowed entrywise snapping error for integer ``R_dir`` (and
            Cartesian reconstruction when ``coordinate_system="cartesian"``).
        translation_tol : float, default 1e-6
            Maximum allowed entrywise rationalization error for direct ``tau``.
        orthogonality_tol : float, default 1e-6
            Maximum allowed entrywise error in ``R_cart^T R_cart - I`` prior to
            exact metric verification.
        max_denominator : int, default 24
            Maximum denominator passed to ``Fraction.limit_denominator`` when
            rationalizing numeric translations (default covers all crystallographic
            fractions 1/2, 1/3, 1/4, 1/6, 1/8, 1/12, 1/24).
        axes : tuple[sympy.Symbol, ...] | None, optional
            Coordinate symbols used for raw tuple inputs (defaults to ``(x,)``,
            ``(x, y)``, ``(x, y, z)``, or ``(x0, ...)``).
        rotation3 : Sequence[Any] | None, optional
            Optional per-operation 3x3 Cartesian ``O(3)`` matrices for raw tuple
            inputs in 1D/2D (or explicit 3D cross-check). For 3D raw tuples with
            ``rotation3=None``, exact ``B R_dir B^-1`` is attached automatically.
        spin : str, default "electron"
            Spin policy (``"electron"`` or ``"trivial"``) for raw tuple inputs.
        symbol : str | None, optional
            Optional group symbol.
        max_order : int, default 512
            Maximum group order when ``close_generators=True``.
        close_generators : bool, default True
            If True, close the rationalized operations via :meth:`from_generators`.
            If False, validate them as an already-closed section via
            :meth:`from_operations`.

        Returns
        -------
        tuple[MagneticSpaceGroup, NumericImportReport]
            The exact magnetic space group and its import-error diagnostics.
        """
        if coordinate_system not in ("direct", "cartesian"):
            raise ValueError(
                f"coordinate_system must be 'direct' or 'cartesian', got {coordinate_system!r}."
            )
        mat_tol_f = validate_nonneg_finite(matrix_tol, "matrix_tol")
        tau_tol_f = validate_nonneg_finite(translation_tol, "translation_tol")
        orth_tol_f = validate_nonneg_finite(orthogonality_tol, "orthogonality_tol")
        if (
            isinstance(max_denominator, bool)
            or not isinstance(max_denominator, int)
            or max_denominator < 1
        ):
            raise ValueError(
                f"max_denominator must be a positive integer, got {max_denominator!r}."
            )
        if spin not in {"electron", "trivial"}:
            raise ValueError(f"spin must be 'electron' or 'trivial', got {spin!r}.")

        frame, _lat, basis, _metric = _require_exact_direct_space(lattice)
        dim = frame.dim
        ops_seq = tuple(operations)
        if not ops_seq:
            raise ValueError("from_numeric requires at least one operation.")
        if rotation3 is not None and len(rotation3) != len(ops_seq):
            raise ValueError(
                f"rotation3 length {len(rotation3)} does not match operations length {len(ops_seq)}."
            )

        b_num = _exact_mat_to_np_float(basis, "lattice.basis")
        b_inv_num = np.linalg.inv(b_num)

        default_axes = _default_axes_for_dim(dim) if axes is None else tuple(axes)
        if len(default_axes) != dim:
            raise ValueError(
                f"axes length {len(default_axes)} does not match lattice dimension {dim}."
            )

        max_mat_err = 0.0
        max_tau_err = 0.0
        max_orth_err = 0.0
        exact_ops: list[MagneticOpr] = []

        for idx, raw in enumerate(ops_seq):
            r_dir_num, tau_dir_num, anti, op_axes, op_spin, raw_rot3, cart_for_err = (
                _unpack_numeric_op(
                    raw,
                    idx=idx,
                    dim=dim,
                    b_num=b_num,
                    b_inv_num=b_inv_num,
                    coordinate_system=coordinate_system,
                    default_axes=default_axes,
                    default_spin=spin,
                    override_rot3=None if rotation3 is None else rotation3[idx],
                )
            )

            # Snap R_dir to exact integer unimodular matrix.
            r_rounded = np.rint(r_dir_num)
            mat_err = float(np.max(np.abs(r_dir_num - r_rounded)))
            if not math.isfinite(mat_err) or float(np.max(np.abs(r_rounded))) > 1e9:
                raise ValueError(
                    f"operations[{idx}] direct matrix entries are out of valid unimodular range."
                )
            r_int_np = r_rounded.astype(np.int64)
            if cart_for_err is not None:
                r_cart_snapped = b_num @ r_int_np.astype(np.float64) @ b_inv_num
                mat_err = max(
                    mat_err, float(np.max(np.abs(cart_for_err - r_cart_snapped)))
                )
            if not math.isfinite(mat_err) or mat_err > mat_tol_f:
                raise ValueError(
                    f"operations[{idx}] linear matrix deviates from integer direct matrix by "
                    f"{mat_err:.3e} > matrix_tol={mat_tol_f:.3e}."
                )

            r_int_rows = tuple(
                tuple(int(r_int_np[i, j]) for j in range(dim)) for i in range(dim)
            )
            det_r = _int_matrix_det(r_int_rows)
            if abs(det_r) != 1:
                raise ValueError(
                    f"operations[{idx}] snapped direct matrix is not unimodular (det={det_r})."
                )

            r_cart_num = b_num @ r_dir_num @ b_inv_num
            orth_err = float(np.max(np.abs(r_cart_num.T @ r_cart_num - np.eye(dim))))
            if not math.isfinite(orth_err) or orth_err > orth_tol_f:
                raise ValueError(
                    f"operations[{idx}] fails numerical orthogonality check "
                    f"(error={orth_err:.3e} > orthogonality_tol={orth_tol_f:.3e})."
                )

            # Rationalize direct translation vector componentwise.
            tau_exact_entries: list[sy.Expr] = []
            for ax in range(dim):
                t_val = float(tau_dir_num[ax])
                if not math.isfinite(t_val):
                    raise ValueError(
                        f"operations[{idx}] translation[{ax}] is non-finite ({t_val!r})."
                    )
                fl = math.floor(t_val)
                frac = Fraction(t_val - fl).limit_denominator(max_denominator)
                t_exact = sy.Integer(fl) + sy.Rational(frac.numerator, frac.denominator)
                t_err = abs(t_val - (fl + float(frac)))
                if t_err > tau_tol_f:
                    raise ValueError(
                        f"operations[{idx}] translation[{ax}]={t_val!r} cannot be rationalized "
                        f"with denominator <= {max_denominator} within translation_tol={tau_tol_f:.3e} "
                        f"(nearest {t_exact}, error={t_err:.3e})."
                    )
                max_tau_err = max(max_tau_err, t_err)
                tau_exact_entries.append(t_exact)

            r_int_sy = sy.ImmutableDenseMatrix(
                [[sy.Integer(v) for v in row] for row in r_int_rows]
            )
            r_cart_exact = sy.ImmutableDenseMatrix(
                sy.simplify(basis @ r_int_sy @ basis.inv())
            )
            rot3_exact, rot3_err = _resolve_numeric_rot3(
                raw_rot3,
                dim=dim,
                r_cart_exact=r_cart_exact,
                mat_tol=mat_tol_f,
                max_denominator=max_denominator,
                label=f"operations[{idx}].rotation3",
            )
            max_mat_err = max(max_mat_err, mat_err, rot3_err)
            max_orth_err = max(max_orth_err, orth_err)

            elem = PointGroupElement(
                irrep=r_int_sy,
                axes=op_axes,
                rotation3=rot3_exact,
                spin=op_spin,
            )
            opr = _make_opr(
                elem,
                Offset(rep=sy.ImmutableDenseMatrix(tau_exact_entries), space=frame),
            )
            exact_ops.append(MagneticOpr(opr=opr, antiunitary=anti))

        if close_generators:
            group = cls.from_generators(
                lattice,
                exact_ops,
                symbol=symbol,
                max_order=max_order,
                embedding=embedding,
            )
        else:
            group = cls.from_operations(
                lattice,
                exact_ops,
                canonicalize=False,
                symbol=symbol,
                embedding=embedding,
            )

        report = NumericImportReport(
            max_matrix_error=max_mat_err,
            max_translation_error=max_tau_err,
            max_orthogonality_error=max_orth_err,
            denominator_limit=max_denominator,
            n_input_operations=len(ops_seq),
            n_group_operations=group.order,
        )
        return group, report


# ---------------------------------------------------------------------------
# Numeric import helpers
# ---------------------------------------------------------------------------


def _default_axes_for_dim(dim: int) -> tuple[sy.Symbol, ...]:
    if dim == 1:
        return (sy.Symbol("x"),)
    if dim == 2:
        return sy.symbols("x y")
    if dim == 3:
        return sy.symbols("x y z")
    return tuple(sy.Symbol(f"x{i}") for i in range(dim))


def _exact_mat_to_np_float(mat: sy.MatrixBase, label: str) -> np.ndarray:
    arr = np.empty((mat.rows, mat.cols), dtype=np.float64)
    for i in range(mat.rows):
        for j in range(mat.cols):
            val = complex(sy.N(mat[i, j], 30))
            if (
                not (math.isfinite(val.real) and math.isfinite(val.imag))
                or abs(val.imag) > 1e-12
            ):
                raise ValueError(
                    f"{label}[{i},{j}] must be finite real, got {mat[i, j]!r}."
                )
            arr[i, j] = float(val.real)
    return arr


def _array_to_real_np(
    raw: Any, expected_shape: tuple[int, ...], label: str
) -> np.ndarray:
    if isinstance(raw, sy.MatrixBase):
        arr = _exact_mat_to_np_float(raw, label)
        if len(expected_shape) == 1 and arr.shape in (
            (expected_shape[0], 1),
            (1, expected_shape[0]),
        ):
            return arr.reshape(expected_shape)
        if arr.shape != expected_shape:
            raise ValueError(
                f"{label} must have shape {expected_shape}, got {arr.shape}."
            )
        return arr
    arr_raw = np.asarray(raw)
    if arr_raw.dtype == np.bool_ or np.iscomplexobj(arr_raw):
        raise ValueError(
            f"{label} must contain real numbers, got dtype {arr_raw.dtype}."
        )
    try:
        arr = arr_raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} could not be converted to a real float array."
        ) from exc
    if len(expected_shape) == 1 and arr.shape in (
        (expected_shape[0], 1),
        (1, expected_shape[0]),
    ):
        arr = arr.reshape(expected_shape)
    if arr.shape != expected_shape:
        raise ValueError(f"{label} must have shape {expected_shape}, got {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} contains non-finite values.")
    return arr


def _unpack_numeric_op(
    raw: MagneticOpr | PointGroupOpr | tuple[Any, Any] | tuple[Any, Any, bool],
    *,
    idx: int,
    dim: int,
    b_num: np.ndarray,
    b_inv_num: np.ndarray,
    coordinate_system: Literal["direct", "cartesian"],
    default_axes: tuple[sy.Symbol, ...],
    default_spin: str,
    override_rot3: Any,
) -> tuple[
    np.ndarray,
    np.ndarray,
    bool,
    tuple[sy.Symbol, ...],
    str,
    Any,
    np.ndarray | None,
]:
    if isinstance(raw, (MagneticOpr, PointGroupOpr)):
        mag = (
            raw
            if isinstance(raw, MagneticOpr)
            else MagneticOpr(opr=raw, antiunitary=False)
        )
        if mag.opr.offset.dim != dim:
            raise ValueError(
                f"operations[{idx}] dimension {mag.opr.offset.dim} does not match lattice dimension {dim}."
            )
        src_b = _exact_mat_to_np_float(
            mag.opr.offset.space.basis, f"operations[{idx}].space.basis"
        )
        src_r = _exact_mat_to_np_float(mag.opr.g.irrep, f"operations[{idx}].irrep")
        src_t = _exact_mat_to_np_float(
            mag.opr.offset.rep, f"operations[{idx}].offset"
        ).reshape(-1)
        change = b_inv_num @ src_b
        change_inv = np.linalg.inv(src_b) @ b_num
        r_dir_num = change @ src_r @ change_inv
        tau_dir_num = change @ src_t
        rot3_src = mag.opr.g.rotation3 if override_rot3 is None else override_rot3
        return (
            r_dir_num,
            tau_dir_num,
            mag.antiunitary,
            mag.opr.g.axes,
            mag.opr.g.spin,
            rot3_src,
            None,
        )

    if not isinstance(raw, tuple) or len(raw) not in (2, 3):
        raise TypeError(
            f"operations[{idx}] must be MagneticOpr, PointGroupOpr, (R, tau), or "
            f"(R, tau, antiunitary); got {type(raw).__name__}."
        )
    r_in = _array_to_real_np(raw[0], (dim, dim), f"operations[{idx}][0]")
    t_in = _array_to_real_np(raw[1], (dim,), f"operations[{idx}][1]")
    if len(raw) == 3:
        if not isinstance(raw[2], bool):
            raise TypeError(
                f"operations[{idx}][2] (antiunitary) must be bool, got {type(raw[2]).__name__}."
            )
        anti = raw[2]
    else:
        anti = False

    if coordinate_system == "direct":
        return r_in, t_in, anti, default_axes, default_spin, override_rot3, None
    r_dir_num = b_inv_num @ r_in @ b_num
    tau_dir_num = b_inv_num @ t_in
    return r_dir_num, tau_dir_num, anti, default_axes, default_spin, override_rot3, r_in


def _resolve_numeric_rot3(
    raw_rot3: Any,
    *,
    dim: int,
    r_cart_exact: sy.ImmutableDenseMatrix,
    mat_tol: float,
    max_denominator: int,
    label: str,
) -> tuple[sy.ImmutableDenseMatrix | None, float]:
    if raw_rot3 is None:
        if dim == 3:
            return r_cart_exact, 0.0
        return None, 0.0

    # If already an exact float-free SymPy matrix, accept directly (exact path verifies O(3) & 3D match).
    if isinstance(raw_rot3, sy.MatrixBase) and not any(
        entry.atoms(sy.Float) for entry in raw_rot3
    ):
        exact = _require_exact_matrix(raw_rot3, label)
        if exact.shape != (3, 3):
            raise ValueError(
                f"{label} must have shape (3, 3), got {tuple(exact.shape)}."
            )
        return exact, 0.0

    rot_num = _array_to_real_np(raw_rot3, (3, 3), label)
    if dim == 3:
        cart_num = _exact_mat_to_np_float(r_cart_exact, "R_cart")
        err = float(np.max(np.abs(rot_num - cart_num)))
        if err > mat_tol:
            raise ValueError(
                f"{label} disagrees with exact 3D Cartesian rotation by {err:.3e} > matrix_tol={mat_tol:.3e}."
            )
        return r_cart_exact, err

    # For 1D/2D numeric rotation3, rationalize entries within tolerance and require exact O(3).
    entries: list[list[sy.Expr]] = []
    max_err = 0.0
    for i in range(3):
        row: list[sy.Expr] = []
        for j in range(3):
            v = float(rot_num[i, j])
            frac = Fraction(v).limit_denominator(max_denominator)
            err = abs(v - float(frac))
            if err > mat_tol:
                raise ValueError(
                    f"{label}[{i},{j}]={v!r} cannot be rationalized within matrix_tol={mat_tol:.3e}; "
                    "pass an exact sympy.ImmutableDenseMatrix for irrational 1D/2D rotation3 entries."
                )
            max_err = max(max_err, err)
            row.append(sy.Rational(frac.numerator, frac.denominator))
        entries.append(row)
    return sy.ImmutableDenseMatrix(entries), max_err


def shift_orbital_space(
    orbital_space: HilbertSpace,
    shift: Offset[Any] | sy.MatrixBase | Sequence[Any],
    *,
    frame: Lattice | AffineSpace | None = None,
    fold_to_unit_cell: bool = False,
) -> HilbertSpace:
    r"""Shift every orbital position in ``orbital_space`` by ``shift`` (:math:`r'_\alpha = r_\alpha - s`).

    Designed to pair with :meth:`MagneticSpaceGroup.shift_origin` so real-space
    coordinates and Seitz translations :math:`\tau'_g = \tau_g + (R_g - I) s`
    transform consistently under a change of origin.

    Parameters
    ----------
    orbital_space : HilbertSpace
        Orbital basis whose :class:`~qten.geometries.spatials.Offset` labels are
        shifted. Basis ordering and scalar coefficients are preserved verbatim.
    shift : Offset | sympy.MatrixBase | Sequence
        Exact origin displacement :math:`s` (no floating-point values).
    frame : Lattice | AffineSpace | None, optional
        Direct primitive coordinate frame. Inferred from the orbital offsets
        when omitted; required if ``orbital_space`` is offset-free.
    fold_to_unit_cell : bool, default False
        If False (default), store exact unwrapped positions ``r_alpha - s`` on
        the plain primitive ``AffineSpace``. If True, reduce each shifted
        position modulo ``Z^d`` into ``[0, 1)^d`` (a pure diagonal Bloch gauge
        relabeling).
    """
    if not isinstance(orbital_space, HilbertSpace):
        raise TypeError(
            f"orbital_space must be HilbertSpace, got {type(orbital_space).__name__}."
        )
    elements = list(orbital_space.elements())
    if not elements:
        return orbital_space

    saw_off = False
    saw_no_off = False
    first_off_space: AffineSpace | None = None
    for psi in elements:
        offs = [rep for rep in psi.base if type(rep) is Offset]
        if len(offs) > 1:
            raise ValueError(
                f"Orbital basis state {psi} carries multiple Offset labels."
            )
        if offs:
            saw_off = True
            if first_off_space is None:
                first_off_space = offs[0].space
        else:
            saw_no_off = True

    if saw_off and saw_no_off:
        raise ValueError("orbital_space mixes states with and without Offset labels.")

    target_space: Lattice | AffineSpace
    if frame is not None:
        target_space = frame
    elif first_off_space is not None:
        target_space = first_off_space
    else:
        raise ValueError(
            "frame must be provided when shifting an offset-free orbital_space."
        )

    clean_frame, _lat, basis, _metric = _require_exact_direct_space(target_space)
    s_vec = _parse_exact_vector_in_frame(shift, clean_frame, basis, label="shift")

    if not saw_off:
        is_int, _ = _strict_is_integer_vector(s_vec)
        if not is_int:
            raise ValueError(
                "Cannot apply a non-integer origin shift to an offset-free orbital_space "
                "(orbitals are implicitly fixed at the cell origin); attach explicit "
                "Offset labels to basis states first."
            )
        return orbital_space

    shifted_states: list[U1Basis] = []
    for psi in elements:
        new_base: list[Any] = []
        for rep in psi.base:
            if type(rep) is Offset:
                r_vec = _parse_exact_vector_in_frame(
                    rep, clean_frame, basis, label="orbital_offset"
                )
                r_new = sy.ImmutableDenseMatrix(sy.simplify(r_vec - s_vec))
                if fold_to_unit_cell:
                    _, r_new = _strict_split_cell_and_frac(r_new)
                new_base.append(Offset(rep=r_new, space=clean_frame))
            else:
                new_base.append(rep)
        shifted_states.append(U1Basis(psi.coef, tuple(new_base)))

    shifted_space = HilbertSpace.new(shifted_states)
    if shifted_space.dim != orbital_space.dim:
        raise ValueError(
            "Origin shift caused distinct orbital basis states to collide."
        )
    return shifted_space


__all__ = [
    "MagneticSpaceGroup",
    "MagneticSpaceGroupType",
    "NumericImportReport",
    "shift_orbital_space",
]
