r"""Magnetic point groups (Types I, II, and III) and Bloch symmetry actions.

This module implements a three-layer architecture matching QTen's symbolic
geometry conventions:

1. **Abstract layer**: [`MagneticPointElement`][qten.pointgroups.magnetic.MagneticPointElement]
   and [`MagneticPointGroup`][qten.pointgroups.magnetic.MagneticPointGroup]
   store exact Cartesian linear operations, antiunitary flags, and group
   closure (Types ``"I"``, ``"II"``, and ``"III"``).
2. **Placed layer**: [`MagneticOpr`][qten.pointgroups.magnetic.MagneticOpr] and
   [`PlacedMagneticPointGroup`][qten.pointgroups.magnetic.PlacedMagneticPointGroup]
   anchor a magnetic point group at a common real-space center :math:`c`.
   Non-origin centers are accepted whenever every operation satisfies
   :math:`\tau_g - (I - R_g) c \in \Lambda` (or exact equality without a
   lattice), naturally rejecting glides, screws, and anti-translations.
3. **Bound layer**: [`BoundMagneticAction`][qten.pointgroups.magnetic.BoundMagneticAction]
   binds a placed group to a momentum mesh and an orbital
   [`HilbertSpace`][qten.symbolics.hilbert_space.HilbertSpace] without
   materializing dense ``(N_k, N_orb, N_orb)`` sewing caches or enumerating
   ``MomentumSpace.elements()``.

Conventions
-----------
- Fractional direct coordinates obey :math:`x = A r`; fractional reciprocal
  coordinates obey :math:`k = G q` with :math:`G = 2\pi (A^{-1})^{\mathsf{T}}`.
- Contragredient momentum action for :math:`m = (\{R_{\mathrm{dir}} \mid \tau_{\mathrm{dir}}\}, \epsilon_m)` is
  :math:`q' = (-1)^{\epsilon_m} R_{\mathrm{dir}}^{-\mathsf{T}} q \pmod{\mathbb{Z}^d}`,
  with wrap vector :math:`\mathbf{G}_m(q) = (-1)^{\epsilon_m} R_{\mathrm{dir}}^{-\mathsf{T}} q - q' \in \mathbb{Z}^d`.
- In QTen's Type-II (cell-periodic) Bloch basis, the sewing matrix factorizes as

  .. math::

      [U_m^{\mathrm{II}}(q)]_{\beta\alpha}
      = e^{+2\pi i q'^T c_\beta}\, [L_m]_{\beta\alpha}\, e^{-2\pi i q'^T w_\alpha(g)},

  where :math:`L_m = U_\Theta^{\epsilon_m} D(g, \Gamma)^{*\epsilon_m}`,
  :math:`r_\alpha = c_\alpha + s_\alpha` are the **actual stored** orbital
  positions (without calling ``.fractional()``), and
  :math:`w_\alpha(g) = \lfloor R_{\mathrm{dir}} r_\alpha + \tau_{\mathrm{dir}} \rfloor`.
- Type-I sewing is related by :math:`V(q) = \operatorname{diag}(e^{+2\pi i q^T r_\alpha})`:

  .. math::

      U_m^{\mathrm{I}}(q)
      = V(q')^\dagger U_m^{\mathrm{II}}(q) V(q)^{*\epsilon_m}
      = V(\mathbf{G}_m(q))\, e^{-2\pi i (m \cdot q)^T \tau_{\mathrm{dir}}}\, L_m.

- Canonical time reversal on a spinless space defaults to the identity, which
  assumes a real local orbital basis. On a spinful space it pairs
  ``(non_spin_key, Spin.up)`` with ``(non_spin_key, Spin.down)`` symbolically
  (independent of basis ordering), using the Condon–Shortley convention
  :math:`-i\sigma_y` matching :func:`qten.pointgroups.residuals.time_reversal_unitary`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import sympy as sy
import torch

from ..geometries import AffineSpace, Lattice, Offset, ReciprocalLattice
from ..linalg._numerics import (
    coarsest_precision_dtype,
    default_normalized_symmetry_tol,
    require_finite_tensor,
    stable_polar_orthonormalize,
    validate_nonneg_finite,
    validate_unit_interval_tol,
)
from ..linalg._parallel import batched_cpu_linalg
from ..linalg.tensors import Tensor
from ..phys.spin import Spin, as_spin
from ..symbolics import (
    HilbertSpace,
    MomentumBlockSpace,
    MomentumSpace,
)
from ..utils.devices import Device
from .elements import (
    PointGroupElement,
    PointGroupOpr,
    element_identity_key,
    is_identity_element,
)
from .finite import FinitePointGroup

MagneticGroupType = Literal["I", "II", "III"]
AntiunitaryClass = Literal["real", "kramers", "non_scalar"]

if TYPE_CHECKING:
    from .action import BoundMagneticAction


# ---------------------------------------------------------------------------
# Exact symbolic and numeric helpers (no sy.nsimplify for integrality checks)
# ---------------------------------------------------------------------------


def _is_exact_integer(expr: sy.Expr, *, float_tol: float = 1e-10) -> bool:
    """Return True iff ``expr`` is an exact integer (or within ``float_tol`` when floating)."""
    val = sy.simplify(expr)
    if val.free_symbols:
        return False
    if isinstance(val, sy.Integer):
        return True
    if val.atoms(sy.Float):
        try:
            num = complex(sy.N(val, 30))
        except (TypeError, ValueError):
            return False
        return (
            abs(num.imag) <= float_tol and abs(num.real - round(num.real)) <= float_tol
        )
    if val.is_integer is True:
        return True
    if val.is_integer is False:
        return False
    try:
        num = complex(sy.N(val, 30))
    except (TypeError, ValueError):
        return False
    if abs(num.imag) > float_tol:
        return False
    nearest = sy.Integer(int(round(num.real)))
    return sy.simplify(val - nearest).equals(0) is True


def _exact_int_value(expr: sy.Expr, *, float_tol: float = 1e-10) -> int:
    """Convert an exact-integer SymPy expression to ``int`` or raise ``ValueError``."""
    if not _is_exact_integer(expr, float_tol=float_tol):
        raise ValueError(f"Expected an integer coordinate, got {expr}.")
    num = complex(sy.N(sy.simplify(expr), 30))
    return int(round(num.real))


def _is_exact_zero(expr: sy.Expr, *, float_tol: float = 1e-10) -> bool:
    val = sy.simplify(expr)
    if val == 0:
        return True
    if val.free_symbols:
        return val.equals(0) is True
    if val.atoms(sy.Float):
        try:
            return abs(complex(sy.N(val, 30))) <= float_tol
        except (TypeError, ValueError):
            return False
    return val.equals(0) is True


def _is_exact_zero_matrix(mat: sy.MatrixBase, *, float_tol: float = 1e-10) -> bool:
    return all(
        _is_exact_zero(mat[i, j], float_tol=float_tol)
        for i in range(mat.rows)
        for j in range(mat.cols)
    )


def _is_integer_matrix(mat: sy.MatrixBase, *, float_tol: float = 1e-10) -> bool:
    return all(
        _is_exact_integer(mat[i, j], float_tol=float_tol)
        for i in range(mat.rows)
        for j in range(mat.cols)
    )


def _split_cell_and_frac(
    vec: sy.MatrixBase, *, float_tol: float = 1e-10
) -> tuple[sy.ImmutableDenseMatrix, sy.ImmutableDenseMatrix]:
    """Split a column vector into ``(integer_cell, frac_in_[0, 1))`` without wrapping."""
    if vec.cols != 1:
        raise ValueError(f"Expected a column vector, got shape {tuple(vec.shape)}.")
    cells: list[sy.Expr] = []
    fracs: list[sy.Expr] = []
    for i in range(vec.rows):
        val = sy.simplify(vec[i, 0])
        if val.free_symbols:
            raise ValueError(
                f"Symbolic free variables are not supported in coordinate {val}."
            )
        if val.atoms(sy.Float):
            num = complex(sy.N(val, 30))
            if abs(num.imag) > float_tol:
                raise ValueError(f"Expected real coordinate, got {val}.")
            real_v = float(num.real)
            fl = math.floor(real_v)
            if abs(real_v - (fl + 1)) <= float_tol:
                cells.append(sy.Integer(fl + 1))
                fracs.append(sy.Integer(0))
            elif abs(real_v - fl) <= float_tol:
                cells.append(sy.Integer(fl))
                fracs.append(sy.Integer(0))
            else:
                cells.append(sy.Integer(fl))
                fracs.append(sy.Float(real_v - fl, 20))
        else:
            fl_expr = sy.floor(val)
            frac_expr = sy.simplify(val - fl_expr)
            if _is_exact_zero(frac_expr - 1, float_tol=0.0):
                cells.append(sy.simplify(fl_expr + 1))
                fracs.append(sy.Integer(0))
            elif _is_exact_zero(frac_expr, float_tol=0.0):
                cells.append(sy.simplify(fl_expr))
                fracs.append(sy.Integer(0))
            else:
                cells.append(sy.simplify(fl_expr))
                fracs.append(frac_expr)
    return (
        sy.ImmutableDenseMatrix(cells),
        sy.ImmutableDenseMatrix(fracs),
    )


def _sympy_mat_to_np_float(mat: sy.MatrixBase, *, tol: float = 1e-10) -> np.ndarray:
    arr = np.empty((mat.rows, mat.cols), dtype=np.float64)
    for i in range(mat.rows):
        for j in range(mat.cols):
            c = complex(sy.N(mat[i, j], 30))
            if abs(c.imag) > tol:
                raise ValueError(f"Expected real matrix entry, got {mat[i, j]}.")
            arr[i, j] = float(c.real)
    return arr


def _sympy_vec_to_np_int(vec: sy.MatrixBase, *, float_tol: float = 1e-10) -> np.ndarray:
    if vec.cols != 1:
        raise ValueError(f"Expected column vector, got shape {tuple(vec.shape)}.")
    return np.array(
        [_exact_int_value(vec[i, 0], float_tol=float_tol) for i in range(vec.rows)],
        dtype=np.int64,
    )


def _sympy_vec_to_np_float(vec: sy.MatrixBase, *, tol: float = 1e-10) -> np.ndarray:
    return _sympy_mat_to_np_float(vec, tol=tol).reshape(-1)


def _element_key(
    elem: PointGroupElement,
) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
    return element_identity_key(elem)


def _mag_elem_key(
    elem: MagneticPointElement,
) -> tuple[tuple[float, ...], tuple[float, ...] | None, bool]:
    irrep_key, rot3_key = _element_key(elem.element)
    return (irrep_key, rot3_key, elem.antiunitary)


def _resolve_real_space(space: AffineSpace | ReciprocalLattice) -> AffineSpace:
    if isinstance(space, ReciprocalLattice):
        return space.dual
    return space


def _offset_rep_in_frame(
    offset: Offset[Any], frame: AffineSpace
) -> sy.ImmutableDenseMatrix:
    """Return ``offset`` coordinates in ``frame`` without supercell wrapping."""
    if offset.space == frame or offset.space.basis == frame.basis:
        return sy.ImmutableDenseMatrix(offset.rep)
    b_new = sy.ImmutableDenseMatrix(frame.basis)
    b_old = sy.ImmutableDenseMatrix(offset.space.basis)
    return sy.ImmutableDenseMatrix(sy.simplify(b_new.inv() @ b_old @ offset.rep))


def _resolve_device(
    device: Device | None, fallback: torch.device | None = None
) -> torch.device:
    if device is not None:
        return device.torch_device()
    if fallback is not None:
        return fallback
    return torch.device("cpu")


def _maybe_polar_orthonormalize_frames(
    data: torch.Tensor, *, tol: float, label: str = "frame"
) -> torch.Tensor:
    """Validate ``||W^H W - I||_F <= tol`` and polar-correct frames above float64 roundoff."""
    tol_f = validate_nonneg_finite(tol, "tol")
    require_finite_tensor(data, label)
    n_rows = int(data.shape[-2])
    r = int(data.shape[-1])
    if r > n_rows:
        raise ValueError(
            f"{label} cannot be orthonormal when band rank {r} exceeds orbital dimension {n_rows}."
        )
    if r == 0 or data.shape[0] == 0:
        return data
    with torch.no_grad():
        eye_r = torch.eye(r, dtype=data.dtype, device=data.device).unsqueeze(0)
        err = float(
            torch.linalg.matrix_norm(data.mH @ data - eye_r, ord="fro").amax().item()
        )
    if not math.isfinite(err) or err > tol_f:
        raise ValueError(
            f"{label} failed orthonormality check (max ||W^H W - I||_F = {err:.3e} > tol={tol_f:.3e})."
        )
    needs_grad = torch.is_grad_enabled() and data.requires_grad
    eps_f64 = float(torch.finfo(torch.float64).eps)
    if needs_grad or err > 32.0 * eps_f64 * math.sqrt(float(max(r, 1))):
        return stable_polar_orthonormalize(data, min_sv=1e-12, label=label)
    return data


# Layer 1 — Abstract Magnetic Point Group
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MagneticPointElement:
    r"""An abstract magnetic point-group element :math:`(R, \epsilon)`.

    Parameters
    ----------
    element : PointGroupElement
        Exact Cartesian linear operation :math:`R`.
    antiunitary : bool, default False
        ``False`` for unitary operations, ``True`` for antiunitary operations
        carrying complex conjugation / time reversal.
    """

    element: PointGroupElement
    antiunitary: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.element, PointGroupElement):
            raise TypeError(
                f"element must be a PointGroupElement, got {type(self.element).__name__}."
            )
        if not isinstance(self.antiunitary, bool):
            raise TypeError(
                f"antiunitary must be a bool, got {type(self.antiunitary).__name__}."
            )

    @property
    def is_unitary(self) -> bool:
        return not self.antiunitary

    @property
    def is_antiunitary(self) -> bool:
        return self.antiunitary

    @property
    def dim(self) -> int:
        return len(self.element.axes)

    @property
    def axes(self) -> tuple[sy.Symbol, ...]:
        return self.element.axes

    @property
    def spin(self) -> str:
        return self.element.spin

    @property
    def cartesian_matrix(self) -> sy.ImmutableDenseMatrix:
        """Cartesian linear representation :math:`R_{\\mathrm{cart}}`."""
        return sy.ImmutableDenseMatrix(self.element.irrep)

    def __matmul__(self, other: MagneticPointElement) -> MagneticPointElement:
        if not isinstance(other, MagneticPointElement):
            return NotImplemented
        return MagneticPointElement(
            element=cast(PointGroupElement, self.element @ other.element),
            antiunitary=self.antiunitary ^ other.antiunitary,
        )

    def inv(self) -> MagneticPointElement:
        return MagneticPointElement(
            element=self.element.inv(),
            antiunitary=self.antiunitary,
        )

    def direct_fractional_matrix(
        self, space: AffineSpace | ReciprocalLattice
    ) -> sy.ImmutableDenseMatrix:
        """Return :math:`R_{\\mathrm{dir}} = A^{-1} R_{\\mathrm{cart}} A` in direct basis coordinates."""
        real = _resolve_real_space(space)
        if real.dim != self.dim:
            raise ValueError(
                f"Space dimension {real.dim} does not match element dimension {self.dim}."
            )
        basis = sy.ImmutableDenseMatrix(real.basis)
        return sy.ImmutableDenseMatrix(
            sy.simplify(basis.inv() @ self.cartesian_matrix @ basis)
        )

    def reciprocal_fractional_matrix(
        self, space: AffineSpace | ReciprocalLattice
    ) -> sy.ImmutableDenseMatrix:
        """Return contragredient spatial reciprocal matrix :math:`R_{\\mathrm{dir}}^{-\\mathsf{T}}`."""
        r_dir = self.direct_fractional_matrix(space)
        return sy.ImmutableDenseMatrix(sy.simplify(r_dir.inv().T))

    def momentum_fractional_matrix(
        self, space: AffineSpace | ReciprocalLattice
    ) -> sy.ImmutableDenseMatrix:
        """Return fractional momentum action :math:`(-1)^{\\epsilon_m} R_{\\mathrm{dir}}^{-\\mathsf{T}}`."""
        r_rec = self.reciprocal_fractional_matrix(space)
        return sy.ImmutableDenseMatrix(-r_rec) if self.antiunitary else r_rec

    def fixpoint_at(self, center: Offset[Any]) -> MagneticOpr:
        """Place this element with exact unwrapped translation :math:`\\tau = (I - R)c`."""
        frame = AffineSpace(basis=center.space.basis)
        c_frame = Offset(rep=sy.ImmutableDenseMatrix(center.rep), space=frame)
        opr = PointGroupOpr(self.element).fixpoint_at(c_frame, rebase=True)
        return MagneticOpr(opr=opr, antiunitary=self.antiunitary)


@dataclass(frozen=True)
class MagneticOpr:
    r"""Affine magnetic Seitz operation :math:`(\{R \mid \tau\}, \epsilon)`.

    Translations are preserved without supercell wrapping when stored on a
    plain :class:`~qten.geometries.spatials.AffineSpace`.
    """

    opr: PointGroupOpr
    antiunitary: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.opr, PointGroupOpr):
            raise TypeError(
                f"opr must be a PointGroupOpr, got {type(self.opr).__name__}."
            )
        if not isinstance(self.antiunitary, bool):
            raise TypeError(
                f"antiunitary must be a bool, got {type(self.antiunitary).__name__}."
            )

    @property
    def is_unitary(self) -> bool:
        return not self.antiunitary

    @property
    def is_antiunitary(self) -> bool:
        return self.antiunitary

    @property
    def dim(self) -> int:
        return self.opr.offset.dim

    @property
    def cartesian_matrix(self) -> sy.ImmutableDenseMatrix:
        """Cartesian linear matrix :math:`B R B^{-1}`."""
        basis = sy.ImmutableDenseMatrix(self.opr.base().basis)
        return sy.ImmutableDenseMatrix(
            sy.simplify(basis @ self.opr.g.irrep @ basis.inv())
        )

    def rebase(self, new_base: AffineSpace) -> MagneticOpr:
        """Re-express linear part and translation in ``new_base`` without wrapping when affine."""
        if self.opr.base() == new_base:
            return self
        return MagneticOpr(opr=self.opr.rebase(new_base), antiunitary=self.antiunitary)

    def inv(self) -> MagneticOpr:
        return MagneticOpr(opr=self.opr.inv(), antiunitary=self.antiunitary)

    def __matmul__(self, other: MagneticOpr) -> MagneticOpr:
        if not isinstance(other, MagneticOpr):
            return NotImplemented
        return MagneticOpr(
            opr=cast(PointGroupOpr, self.opr @ other.opr),
            antiunitary=self.antiunitary ^ other.antiunitary,
        )

    def direct_fractional_matrix(
        self, space: AffineSpace | ReciprocalLattice
    ) -> sy.ImmutableDenseMatrix:
        real = _resolve_real_space(space)
        return sy.ImmutableDenseMatrix(
            self.rebase(AffineSpace(basis=real.basis)).opr.g.irrep
        )

    def reciprocal_fractional_matrix(
        self, space: AffineSpace | ReciprocalLattice
    ) -> sy.ImmutableDenseMatrix:
        r_dir = self.direct_fractional_matrix(space)
        return sy.ImmutableDenseMatrix(sy.simplify(r_dir.inv().T))

    def momentum_fractional_matrix(
        self, space: AffineSpace | ReciprocalLattice
    ) -> sy.ImmutableDenseMatrix:
        r_rec = self.reciprocal_fractional_matrix(space)
        return sy.ImmutableDenseMatrix(-r_rec) if self.antiunitary else r_rec

    def translation_in(
        self, space: AffineSpace | ReciprocalLattice
    ) -> sy.ImmutableDenseMatrix:
        real = _resolve_real_space(space)
        frame = AffineSpace(basis=real.basis)
        return sy.ImmutableDenseMatrix(self.rebase(frame).opr.offset.rep)

    def linear_element(self) -> MagneticPointElement:
        """Return the abstract Cartesian :class:`MagneticPointElement`."""
        cart_space = AffineSpace(basis=sy.ImmutableDenseMatrix.eye(self.dim))
        cart_opr = self.rebase(cart_space)
        return MagneticPointElement(
            element=cart_opr.opr.g, antiunitary=self.antiunitary
        )


def _extract_unitary_elements(
    group: FinitePointGroup | Sequence[PointGroupElement],
) -> tuple[PointGroupElement, ...]:
    if isinstance(group, FinitePointGroup):
        return group.elements()
    elems = tuple(group)
    if not elems:
        raise ValueError("Expected at least one PointGroupElement.")
    return elems


def _order_magnetic_elements(
    elements: Sequence[MagneticPointElement],
) -> tuple[MagneticPointElement, ...]:
    """Order identity first, remaining unitary elements next, antiunitary coset last."""
    ident: list[MagneticPointElement] = []
    unitary: list[MagneticPointElement] = []
    anti: list[MagneticPointElement] = []
    for elem in elements:
        if not elem.antiunitary and is_identity_element(elem.element):
            ident.append(elem)
        elif not elem.antiunitary:
            unitary.append(elem)
        else:
            anti.append(elem)
    return tuple(ident + unitary + anti)


def _close_magnetic_generators(
    generators: Sequence[MagneticPointElement], *, max_order: int = 512
) -> tuple[MagneticPointElement, ...]:
    if not generators:
        raise ValueError("MagneticPointGroup requires at least one generator.")
    if max_order < 1:
        raise ValueError(f"max_order must be >= 1, got {max_order}.")
    first = generators[0]
    axes = first.axes
    spin = first.spin
    dim = len(axes)
    any_rot3 = any(gen.element.rotation3 is not None for gen in generators)
    all_rot3 = all(gen.element.rotation3 is not None for gen in generators)
    if any_rot3 and not all_rot3:
        if dim == 3:
            generators = tuple(
                gen
                if gen.element.rotation3 is not None
                else MagneticPointElement(
                    gen.element.with_irrep(
                        gen.element.irrep, rotation3=gen.element.irrep
                    ),
                    antiunitary=gen.antiunitary,
                )
                for gen in generators
            )
        else:
            raise ValueError(
                "All lower-dimensional generators must store rotation3, or none of them."
            )
    has_rot3 = any_rot3
    for gen in generators[1:]:
        if gen.axes != axes:
            raise ValueError("All generators must share the same ordered axes.")
        if gen.spin != spin:
            raise ValueError("All generators must share the same spin policy.")
    ident_rot3 = sy.ImmutableDenseMatrix.eye(3) if has_rot3 else None
    identity = MagneticPointElement(
        element=PointGroupElement(
            irrep=sy.ImmutableDenseMatrix.eye(dim),
            axes=axes,
            rotation3=ident_rot3,
            spin=spin,
        ),
        antiunitary=False,
    )
    seen: dict[
        tuple[tuple[float, ...], tuple[float, ...] | None, bool], MagneticPointElement
    ] = {}
    queue: deque[MagneticPointElement] = deque()

    def _add(cand: MagneticPointElement) -> None:
        key = _mag_elem_key(cand)
        if key in seen:
            return
        if len(seen) >= max_order:
            raise ValueError(
                f"Failed to close MagneticPointGroup within max_order={max_order}."
            )
        seen[key] = cand
        queue.append(cand)

    _add(identity)
    for gen in generators:
        _add(gen)
    while queue:
        cur = queue.popleft()
        for gen in generators:
            _add(gen @ cur)
            _add(cur @ gen)
    return _order_magnetic_elements(tuple(seen.values()))


@dataclass(frozen=True)
class MagneticPointGroup:
    r"""Finite magnetic point group of Type ``"I"``, ``"II"``, or ``"III"``.

    Stores exact closed elements ordered with the identity first, the unitary
    subgroup :math:`H` next, and the antiunitary coset (if any) last.
    """

    elements: tuple[MagneticPointElement, ...]
    axes: tuple[sy.Symbol, ...]
    spin: str = "electron"
    symbol: str | None = None

    def __post_init__(self) -> None:
        if not self.elements:
            raise ValueError("MagneticPointGroup requires at least one element.")
        if self.spin not in {"electron", "trivial"}:
            raise ValueError(
                f"spin must be 'electron' or 'trivial', got {self.spin!r}."
            )
        dim = len(self.axes)
        any_rot3 = any(elem.element.rotation3 is not None for elem in self.elements)
        all_rot3 = all(elem.element.rotation3 is not None for elem in self.elements)
        if any_rot3 and not all_rot3:
            if dim == 3:
                normalized_elems = tuple(
                    elem
                    if elem.element.rotation3 is not None
                    else MagneticPointElement(
                        elem.element.with_irrep(
                            elem.element.irrep, rotation3=elem.element.irrep
                        ),
                        antiunitary=elem.antiunitary,
                    )
                    for elem in self.elements
                )
                object.__setattr__(self, "elements", normalized_elems)
            else:
                raise ValueError(
                    "All lower-dimensional elements must store rotation3, or none of them."
                )
        has_rot3 = any_rot3
        seen: dict[
            tuple[tuple[float, ...], tuple[float, ...] | None, bool],
            MagneticPointElement,
        ] = {}
        for elem in self.elements:
            if not isinstance(elem, MagneticPointElement):
                raise TypeError(
                    f"elements must contain MagneticPointElement, got {type(elem).__name__}."
                )
            if elem.axes != self.axes:
                raise ValueError("All elements must share the group's ordered axes.")
            if elem.spin != self.spin:
                raise ValueError("All elements must share the group's spin policy.")
            if elem.cartesian_matrix.shape != (dim, dim):
                raise ValueError("Element matrix shape must match axes dimension.")
            key = _mag_elem_key(elem)
            if key in seen:
                raise ValueError("Duplicate element in MagneticPointGroup.")
            seen[key] = elem

        ident_rot3 = sy.ImmutableDenseMatrix.eye(3) if has_rot3 else None
        ident = MagneticPointElement(
            PointGroupElement(
                irrep=sy.ImmutableDenseMatrix.eye(dim),
                axes=self.axes,
                rotation3=ident_rot3,
                spin=self.spin,
            ),
            antiunitary=False,
        )
        if _mag_elem_key(ident) not in seen:
            raise ValueError(
                "MagneticPointGroup must contain the unitary identity element."
            )
        for left in self.elements:
            if _mag_elem_key(left.inv()) not in seen:
                raise ValueError("MagneticPointGroup is not closed under inverses.")
            for right in self.elements:
                if _mag_elem_key(left @ right) not in seen:
                    raise ValueError(
                        "MagneticPointGroup is not closed under composition."
                    )

        n_u = sum(1 for e in self.elements if not e.antiunitary)
        n_a = len(self.elements) - n_u
        if n_a not in (0, n_u):
            raise ValueError(
                "Unitary subgroup must have index 1 or 2 in MagneticPointGroup "
                f"(got {n_u} unitary, {n_a} antiunitary)."
            )

    @property
    def order(self) -> int:
        return len(self.elements)

    @property
    def unitary_subgroup(self) -> tuple[MagneticPointElement, ...]:
        return tuple(e for e in self.elements if not e.antiunitary)

    @property
    def antiunitary_coset(self) -> tuple[MagneticPointElement, ...]:
        return tuple(e for e in self.elements if e.antiunitary)

    @property
    def contains_time_reversal(self) -> bool:
        return any(
            e.antiunitary and is_identity_element(e.element) for e in self.elements
        )

    @property
    def group_type(self) -> MagneticGroupType:
        if not self.antiunitary_coset:
            return "I"
        if self.contains_time_reversal:
            return "II"
        return "III"

    def unitary_point_group(self) -> FinitePointGroup:
        """Return the unitary subgroup :math:`H` as a :class:`FinitePointGroup`."""
        members = self.unitary_subgroup
        gens = tuple(e.element for e in members if not is_identity_element(e.element))
        if not gens:
            gens = (members[0].element,)
        return FinitePointGroup(
            generators=gens,
            axes=self.axes,
            symbol=None,
            irreps=None,
            spinor_irreps=None,
            spin=self.spin,
            class_indices=None,
        )

    @classmethod
    def from_generators(
        cls,
        generators: Sequence[MagneticPointElement | PointGroupElement],
        *,
        symbol: str | None = None,
        max_order: int = 512,
    ) -> MagneticPointGroup:
        if not generators:
            raise ValueError(
                "MagneticPointGroup.from_generators requires at least one generator."
            )
        converted = tuple(
            g
            if isinstance(g, MagneticPointElement)
            else MagneticPointElement(g, antiunitary=False)
            for g in generators
        )
        closed = _close_magnetic_generators(converted, max_order=max_order)
        return cls(
            elements=closed,
            axes=closed[0].axes,
            spin=closed[0].spin,
            symbol=symbol,
        )

    @classmethod
    def type_i(
        cls,
        group: FinitePointGroup | Sequence[PointGroupElement],
        *,
        symbol: str | None = None,
        max_order: int = 512,
    ) -> MagneticPointGroup:
        elems = _extract_unitary_elements(group)
        if symbol is None and isinstance(group, FinitePointGroup):
            symbol = group.symbol
        return cls.from_generators(elems, symbol=symbol, max_order=max_order)

    @classmethod
    def type_ii(
        cls,
        group: FinitePointGroup | Sequence[PointGroupElement],
        *,
        symbol: str | None = None,
        max_order: int = 512,
    ) -> MagneticPointGroup:
        elems = _extract_unitary_elements(group)
        first = elems[0]
        dim = len(first.axes)
        ident_rot3 = (
            sy.ImmutableDenseMatrix.eye(3) if first.rotation3 is not None else None
        )
        tr_elem = MagneticPointElement(
            element=PointGroupElement(
                irrep=sy.ImmutableDenseMatrix.eye(dim),
                axes=first.axes,
                rotation3=ident_rot3,
                spin=first.spin,
            ),
            antiunitary=True,
        )
        mg = cls.from_generators((*elems, tr_elem), symbol=symbol, max_order=max_order)
        if mg.group_type != "II":
            raise ValueError(
                f"Expected Type II magnetic point group, got {mg.group_type!r}."
            )
        return mg

    @classmethod
    def type_iii(
        cls,
        unitary_group: FinitePointGroup | Sequence[PointGroupElement],
        antiunitary_generator: MagneticPointElement | PointGroupElement,
        *,
        symbol: str | None = None,
        max_order: int = 512,
    ) -> MagneticPointGroup:
        h_group = cls.type_i(unitary_group, max_order=max_order)
        if isinstance(antiunitary_generator, MagneticPointElement):
            if not antiunitary_generator.antiunitary:
                raise ValueError(
                    "antiunitary_generator must have antiunitary=True when passed as MagneticPointElement."
                )
            a0 = antiunitary_generator
        else:
            a0 = MagneticPointElement(antiunitary_generator, antiunitary=True)

        h_spatial_keys = {_element_key(e.element) for e in h_group.elements}
        if _element_key(a0.element) in h_spatial_keys:
            raise ValueError(
                "antiunitary_generator's linear part already belongs to unitary_group; "
                "use MagneticPointGroup.type_ii instead."
            )
        mg = cls.from_generators(
            (*(e.element for e in h_group.elements), a0),
            symbol=symbol,
            max_order=max_order,
        )
        if mg.group_type != "III" or mg.order != 2 * h_group.order:
            raise ValueError(
                "unitary_group and antiunitary_generator do not generate a Type III "
                f"index-2 magnetic point group (|H|={h_group.order}, |M|={mg.order}, "
                f"type={mg.group_type!r})."
            )
        return mg

    def fixpoint_at(self, center: Offset[Any]) -> PlacedMagneticPointGroup:
        """Anchor this group at real-space center ``center`` with exact translations."""
        lat = center.space if isinstance(center.space, Lattice) else None
        frame = AffineSpace(basis=center.space.basis)
        c_frame = Offset(rep=sy.ImmutableDenseMatrix(center.rep), space=frame)
        ops = tuple(elem.fixpoint_at(c_frame) for elem in self.elements)
        return PlacedMagneticPointGroup(
            group=self,
            center=center,
            operations=ops,
            lattice=lat,
        )


# ---------------------------------------------------------------------------
# Layer 2 — Placed Magnetic Point Group (common fixpoint congruence)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlacedMagneticPointGroup:
    r"""A :class:`MagneticPointGroup` anchored at a common real-space center :math:`c`.

    Every operation :math:`(\{R_g \mid \tau_g\}, \epsilon_g)` satisfies
    :math:`\tau_g - (I - R_g) c \in \Lambda` when a lattice is supplied, or
    exact equality :math:`\tau_g = (I - R_g) c` without a lattice.
    """

    group: MagneticPointGroup
    center: Offset[Any]
    operations: tuple[MagneticOpr, ...]
    lattice: Lattice | None = None

    def __post_init__(self) -> None:
        if len(self.operations) != self.group.order:
            raise ValueError(
                f"operations length {len(self.operations)} does not match group order {self.group.order}."
            )
        for elem, op in zip(self.group.elements, self.operations, strict=True):
            if _mag_elem_key(op.linear_element()) != _mag_elem_key(elem):
                raise ValueError(
                    "PlacedMagneticPointGroup operations must align 1-to-1 with group.elements."
                )

    @classmethod
    def from_seitz(
        cls,
        operations: Sequence[MagneticOpr | PointGroupOpr],
        *,
        center: Offset[Any],
        lattice: Lattice | None = None,
        canonicalize: bool = False,
        symbol: str | None = None,
        max_order: int = 512,
    ) -> PlacedMagneticPointGroup:
        r"""Build a placed magnetic point group from Seitz representatives.

        Validates the **common fixpoint condition** for every operation:

        - With a lattice :math:`\Lambda`: :math:`\tau_g - (I - R_g) c \in \Lambda`.
        - Without a lattice: :math:`\tau_g = (I - R_g) c` identically.

        Non-origin inversions, rotations, and mirrors are accepted, while true
        glides, screws, anti-translations (:math:`\{E \mid \tau\}, \tau \notin \Lambda`),
        and operations with inconsistent fixpoints raise ``ValueError``.
        """
        if not operations:
            raise ValueError("from_seitz requires at least one operation.")
        if len(operations) > max_order:
            raise ValueError(f"Number of operations exceeds max_order={max_order}.")

        lat = (
            lattice
            if lattice is not None
            else (center.space if isinstance(center.space, Lattice) else None)
        )
        frame = (
            AffineSpace(basis=lat.basis)
            if lat is not None
            else AffineSpace(basis=center.space.basis)
        )
        c_rep = _offset_rep_in_frame(center, frame)
        c_frame = Offset(rep=c_rep, space=frame)
        dim = frame.dim
        eye = sy.eye(dim)

        by_key: dict[
            tuple[tuple[float, ...], tuple[float, ...] | None, bool],
            tuple[MagneticPointElement, MagneticOpr],
        ] = {}
        for idx, raw_op in enumerate(operations):
            if isinstance(raw_op, MagneticOpr):
                mag_op = raw_op
            elif isinstance(raw_op, PointGroupOpr):
                mag_op = MagneticOpr(opr=raw_op, antiunitary=False)
            else:
                raise TypeError(
                    f"operations entries must be MagneticOpr or PointGroupOpr, got {type(raw_op).__name__}."
                )
            op_f = mag_op.rebase(frame)
            r_dir = sy.ImmutableDenseMatrix(op_f.opr.g.irrep)
            tau_dir = sy.ImmutableDenseMatrix(op_f.opr.offset.rep)
            expected_tau = sy.ImmutableDenseMatrix(sy.simplify((eye - r_dir) @ c_rep))
            delta = sy.ImmutableDenseMatrix(sy.simplify(tau_dir - expected_tau))

            if lat is not None:
                if not all(_is_exact_integer(delta[i, 0]) for i in range(dim)):
                    raise ValueError(
                        f"Operation #{idx} (antiunitary={op_f.antiunitary}, tau={tau_dir.T.tolist()[0]}) "
                        f"violates common fixpoint congruence tau - (I - R) c in Z^d at center "
                        f"{c_rep.T.tolist()[0]} (residual={delta.T.tolist()[0]}). "
                        "Glides, screws, anti-translations, and mismatched fixpoints are rejected."
                    )
            elif not _is_exact_zero_matrix(delta):
                raise ValueError(
                    f"Operation #{idx} (antiunitary={op_f.antiunitary}, tau={tau_dir.T.tolist()[0]}) "
                    f"violates exact common fixpoint tau = (I - R) c at center "
                    f"{c_rep.T.tolist()[0]} (residual={delta.T.tolist()[0]})."
                )

            lin_elem = op_f.linear_element()
            key = _mag_elem_key(lin_elem)
            if key in by_key:
                prev_tau = by_key[key][1].opr.offset.rep
                diff_tau = sy.ImmutableDenseMatrix(sy.simplify(tau_dir - prev_tau))
                ok = (
                    all(_is_exact_integer(diff_tau[i, 0]) for i in range(dim))
                    if lat is not None
                    else _is_exact_zero_matrix(diff_tau)
                )
                if not ok:
                    raise ValueError(
                        f"Conflicting Seitz representatives for element #{idx} "
                        f"(translation difference {diff_tau.T.tolist()[0]})."
                    )
                continue
            by_key[key] = (lin_elem, op_f)

        ordered_elems = _order_magnetic_elements([pair[0] for pair in by_key.values()])
        try:
            group = MagneticPointGroup(
                elements=ordered_elems,
                axes=ordered_elems[0].axes,
                spin=ordered_elems[0].spin,
                symbol=symbol,
            )
        except ValueError as exc:
            raise ValueError(
                f"Operations passed to from_seitz do not form a closed magnetic point group: {exc}"
            ) from exc

        if canonicalize:
            ordered_ops = tuple(elem.fixpoint_at(c_frame) for elem in group.elements)
        else:
            ordered_ops = tuple(
                by_key[_mag_elem_key(elem)][1] for elem in group.elements
            )

        return cls(
            group=group,
            center=center,
            operations=ordered_ops,
            lattice=lat,
        )

    def bind(
        self,
        momentum_space: MomentumSpace | MomentumBlockSpace,
        orbital_space: HilbertSpace,
        *,
        tr_unitary: Tensor[Any] | None = None,
        check_tr: bool = True,
        tr_tol: float | None = None,
        device: Device | None = None,
    ) -> BoundMagneticAction:
        """Bind this placed group to a momentum mesh and orbital Hilbert space.

        Convenience compatibility wrapper delegating to
        :func:`qten.pointgroups.action.bind_symmetry`.
        """
        from .action import bind_symmetry

        return bind_symmetry(
            self,
            momentum_space,
            orbital_space,
            tr_unitary=tr_unitary,
            check_tr=check_tr,
            tr_tol=tr_tol,
            device=device,
        )


# ---------------------------------------------------------------------------
# Symbolic spin-partner time-reversal unitary
# ---------------------------------------------------------------------------


def build_time_reversal_unitary(
    space: HilbertSpace,
    *,
    device: Device | None = None,
) -> Tensor[Any]:
    r"""Build the canonical local time-reversal unitary :math:`U_\Theta` on ``space``.

    - On a **spinless** space, returns the identity (assuming a real local
      orbital basis), with :math:`U_\Theta' = P^\dagger U_\Theta P^*` phase
      covariance if basis states carry complex :attr:`U1Basis.coef` factors.
    - On a **spinful** space, pairs ``(non_spin_key, Spin.up)`` and
      ``(non_spin_key, Spin.down)`` symbolically (independent of basis order)
      using the Condon–Shortley convention :math:`-i\sigma_y`, matching
      :func:`qten.pointgroups.residuals.time_reversal_unitary`.

    Raises
    ------
    ValueError
        If the space mixes spinful and spinless states, mixes :class:`Spin`
        objects with string spin labels, carries multiple spin labels on one
        state, lacks a spin partner, or has non-unit-modulus basis coefficients.
    """
    if not isinstance(space, HilbertSpace):
        raise TypeError(f"Expected HilbertSpace, got {type(space).__name__}.")
    torch_dev = _resolve_device(device)
    elements = list(space.elements())
    n_orb = len(elements)

    saw_spin = False
    saw_spinless = False
    styles: set[str] = set()
    parsed: list[tuple[tuple[Any, ...], Spin | None, complex, int]] = []
    index_of: dict[tuple[tuple[Any, ...], Spin], tuple[int, complex]] = {}

    for psi in elements:
        j = int(space.structure[psi])
        coef = complex(sy.N(psi.coef, 30))
        if abs(abs(coef) - 1.0) > 1e-10:
            raise ValueError(
                f"build_time_reversal_unitary requires unit-modulus basis coefficients, "
                f"got |coef|={abs(coef):.3e} for {psi}."
            )
        spins: list[Spin] = []
        nons: list[Any] = []
        for rep in psi.base:
            sp = as_spin(rep)
            if sp is not None:
                spins.append(sp)
                styles.add("spin_obj" if type(rep) is Spin else "str")
            else:
                nons.append(rep)
        if len(spins) > 1:
            raise ValueError(f"Basis state {psi} carries multiple spin labels.")
        if spins:
            saw_spin = True
            sp = spins[0]
            nons_key = tuple(nons)
            key = (nons_key, sp)
            if key in index_of:
                raise ValueError(
                    f"Duplicate (orbital, spin) key {key} encountered in {space}."
                )
            index_of[key] = (j, coef)
            parsed.append((nons_key, sp, coef, j))
        else:
            saw_spinless = True
            parsed.append((tuple(nons), None, coef, j))

    if saw_spin and saw_spinless:
        raise ValueError(
            "build_time_reversal_unitary rejects mixed spinful and spinless Hilbert spaces."
        )
    if len(styles) > 1:
        raise ValueError(
            'A spinful Hilbert space cannot mix Spin objects with legacy "up"/"down" strings.'
        )

    if not saw_spin:
        # Spinless real-orbital convention: U_T = I on raw rays; covariant under diag(coef).
        arr = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for _nons, _sp, coef, j in parsed:
            arr[j, j] = coef.conjugate() * coef.conjugate()
        data = torch.from_numpy(arr).to(device=torch_dev, dtype=torch.complex128)
        return Tensor(data=data, dims=(space, space))

    arr = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for nons_key, sp, coef_in, j in parsed:
        assert sp is not None
        partner_spin = Spin.down if sp.is_up else Spin.up
        found = index_of.get((nons_key, partner_spin))
        if found is None:
            raise ValueError(
                f"Missing spin partner ({nons_key}, {partner_spin}) in {space}."
            )
        i, coef_out = found
        sign = 1.0 if sp.is_up else -1.0
        arr[i, j] = coef_out.conjugate() * coef_in.conjugate() * sign
    data = torch.from_numpy(arr).to(device=torch_dev, dtype=torch.complex128)
    return Tensor(data=data, dims=(space, space))


# ---------------------------------------------------------------------------
# Antiunitary classification and canonical bases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AntiunitarySquareInfo:
    r"""Classification of an antiunitary matrix square :math:`M M^*` on a fixed fiber."""

    classification: AntiunitaryClass
    sign: int | None
    residual: float
    square_matrix: Tensor[Any]


def _align_rank2_square_matrix(matrix: Tensor[Any], fn_name: str) -> Tensor[Any]:
    if matrix.rank() != 2:
        raise ValueError(
            f"{fn_name} requires a rank-2 square matrix, got rank {matrix.rank()}."
        )
    if matrix.data.shape[0] != matrix.data.shape[1]:
        raise ValueError(
            f"{fn_name} requires a square matrix, got shape {tuple(matrix.data.shape)}."
        )
    if matrix.dims[0] != matrix.dims[1]:
        try:
            return matrix.align(1, matrix.dims[0])
        except Exception as exc:
            raise ValueError(
                f"{fn_name} requires compatible row and column spaces."
            ) from exc
    return matrix


def classify_antiunitary_matrix(
    matrix: Tensor[Any],
    *,
    tol: float | None = None,
    unitarity_tol: float | None = None,
) -> AntiunitarySquareInfo:
    r"""Classify a unitary matrix :math:`M` representing an antiunitary operator :math:`MK`.

    Returns ``classification="real"`` if :math:`M M^* = +I`, ``"kramers"`` if
    :math:`M M^* = -I`, and ``"non_scalar"`` otherwise.

    Both ``tol`` (normalized classification threshold on
    :math:`\|M M^* \mp I\|_F / \sqrt{n}`) and ``unitarity_tol`` (normalized
    unitarity threshold on :math:`\|M^\dagger M - I\|_F / \sqrt{n}`) must be
    strictly less than ``1.0`` so ``"real"`` and ``"kramers"`` acceptance
    regions never overlap and rank-collapsed / zero matrices cannot pass
    unitarity. When ``tol`` is ``None``, a dtype- and rank-aware default is
    computed (raising ``ValueError`` for low-precision dtypes whose roundoff
    exceeds the reliable bound). When ``unitarity_tol`` is ``None``, defaults
    to ``min(tol, 0.25)``.
    """
    tol_override = (
        validate_unit_interval_tol(tol, "tol", upper_exclusive=1.0)
        if tol is not None
        else None
    )
    unit_tol_override = (
        validate_unit_interval_tol(unitarity_tol, "unitarity_tol", upper_exclusive=1.0)
        if unitarity_tol is not None
        else None
    )
    mat = _align_rank2_square_matrix(matrix, "classify_antiunitary_matrix")
    require_finite_tensor(mat.data, "classify_antiunitary_matrix")
    n = int(mat.data.shape[0])
    tol_f = (
        default_normalized_symmetry_tol(mat.data.dtype, rank=n)
        if tol_override is None
        else tol_override
    )
    unit_tol_f = min(tol_f, 0.25) if unit_tol_override is None else unit_tol_override
    m = mat.data.to(dtype=torch.complex128)
    require_finite_tensor(m, "classify_antiunitary_matrix")
    if n == 0:
        sq = Tensor(
            data=torch.empty((0, 0), dtype=torch.complex128, device=m.device),
            dims=mat.dims,
        )
        return AntiunitarySquareInfo(
            classification="real", sign=1, residual=0.0, square_matrix=sq
        )
    eye = torch.eye(n, dtype=torch.complex128, device=m.device)
    scale = math.sqrt(float(n))
    unit_err = float(torch.linalg.matrix_norm(m.mH @ m - eye, ord="fro").item()) / scale
    if not math.isfinite(unit_err) or unit_err > unit_tol_f:
        raise ValueError(
            "Antiunitary matrix is not unitary "
            f"(||M^H M - I||_F / sqrt(n) = {unit_err:.3e} > unitarity_tol={unit_tol_f:.3e})."
        )
    sq_raw = m @ m.conj()
    res_plus = float(torch.linalg.matrix_norm(sq_raw - eye, ord="fro").item()) / scale
    res_minus = float(torch.linalg.matrix_norm(sq_raw + eye, ord="fro").item()) / scale
    if not math.isfinite(res_plus) or not math.isfinite(res_minus):
        raise ValueError(
            "classify_antiunitary_matrix encountered non-finite residuals."
        )
    sq_t = Tensor(data=sq_raw, dims=mat.dims)
    if res_plus <= tol_f:
        return AntiunitarySquareInfo("real", 1, res_plus, sq_t)
    if res_minus <= tol_f:
        return AntiunitarySquareInfo("kramers", -1, res_minus, sq_t)
    return AntiunitarySquareInfo("non_scalar", None, min(res_plus, res_minus), sq_t)


def _prepare_subspace_antiunitary(
    cols: Tensor[Any],
    matrix: Tensor[Any],
    *,
    tol: float | None,
    fn_name: str,
) -> tuple[torch.Tensor, torch.Tensor, tuple[Any, ...], AntiunitarySquareInfo]:
    tol_override = (
        validate_unit_interval_tol(tol, "tol", upper_exclusive=1.0)
        if tol is not None
        else None
    )
    if cols.rank() != 2:
        raise ValueError(
            f"{fn_name} requires a rank-2 column frame, got rank {cols.rank()}."
        )
    mat = _align_rank2_square_matrix(matrix, fn_name)
    cols_al = cols.align(0, mat.dims[0]) if cols.dims[0] != mat.dims[0] else cols
    require_finite_tensor(cols_al.data, f"{fn_name} cols")
    require_finite_tensor(mat.data, f"{fn_name} matrix")
    n_orb, r = int(cols_al.data.shape[0]), int(cols_al.data.shape[1])
    coarsest_dt = coarsest_precision_dtype((cols_al.data.dtype, mat.data.dtype))
    tol_f = (
        default_normalized_symmetry_tol(coarsest_dt, rank=max(n_orb, r, 1))
        if tol_override is None
        else tol_override
    )
    unit_tol_f = min(tol_f, 0.25)
    w = cols_al.data.to(dtype=torch.complex128)
    m = mat.data.to(dtype=torch.complex128, device=w.device)
    require_finite_tensor(w, f"{fn_name} cols")
    require_finite_tensor(m, f"{fn_name} matrix")
    w = _maybe_polar_orthonormalize_frames(
        w.unsqueeze(0), tol=max(tol_f, 1e-10), label="cols"
    )[0]
    if r == 0:
        s = torch.empty((0, 0), dtype=torch.complex128, device=w.device)
        info = AntiunitarySquareInfo(
            "real",
            1,
            0.0,
            Tensor(data=s, dims=(cols_al.dims[1], cols_al.dims[1])),
        )
        return w, s, cols_al.dims, info

    eye_n = torch.eye(n_orb, dtype=torch.complex128, device=w.device)
    unit_err = float(
        torch.linalg.matrix_norm(m.mH @ m - eye_n, ord="fro").item()
    ) / math.sqrt(float(n_orb))
    if not math.isfinite(unit_err) or unit_err > unit_tol_f:
        raise ValueError(
            f"{fn_name} requires a unitary matrix M "
            f"(||M^H M - I||_F / sqrt(n) = {unit_err:.3e} > tol={unit_tol_f:.3e})."
        )
    mw_conj = m @ w.conj()
    s = w.mH @ mw_conj
    leak = float(
        torch.linalg.matrix_norm(mw_conj - w @ s, ord="fro").item()
    ) / math.sqrt(float(r))
    if not math.isfinite(leak) or leak > tol_f:
        raise ValueError(
            f"{fn_name} requires cols to span an invariant subspace of M K "
            f"(leakage residual {leak:.3e} > tol={tol_f:.3e})."
        )
    info = classify_antiunitary_matrix(
        Tensor(data=s, dims=(cols_al.dims[1], cols_al.dims[1])),
        tol=tol_f,
        unitarity_tol=unit_tol_f,
    )
    return w, s, cols_al.dims, info


def _takagi_real_symmetric_unitary(
    s: torch.Tensor,
    *,
    tol: float = 1e-10,
    _allow_rotate: bool = True,
) -> torch.Tensor:
    """Deterministic unitary ``Q`` satisfying ``S Q* = Q`` for unitary symmetric ``S``."""
    r = int(s.shape[0])
    if r == 0:
        return torch.empty((0, 0), dtype=torch.complex128, device=s.device)
    sym = 0.5 * (s + s.T)
    a_re = 0.5 * (sym.real + sym.real.T)
    b_im = 0.5 * (sym.imag + sym.imag.T)
    evals_a, evecs_a = batched_cpu_linalg(torch.linalg.eigh, a_re)

    # Simultaneously diagonalize commuting real symmetric blocks (a_re, b_im).
    o_cols: list[torch.Tensor] = []
    block_tol = 1e-12
    idx = 0
    while idx < r:
        end = idx + 1
        while end < r and float((evals_a[end] - evals_a[idx]).item()) <= block_tol:
            end += 1
        u_blk = evecs_a[:, idx:end]
        if end - idx > 1:
            b_sub = u_blk.T @ b_im @ u_blk
            b_sub = 0.5 * (b_sub + b_sub.T)
            _eb, vb = batched_cpu_linalg(torch.linalg.eigh, b_sub)
            u_blk = u_blk @ vb
        o_cols.append(u_blk)
        idx = end
    o_mat = torch.cat(o_cols, dim=1)
    o_mat_c = o_mat.to(dtype=torch.complex128)
    diag_mat = o_mat_c.T @ sym @ o_mat_c
    off_diag = float(
        torch.linalg.matrix_norm(
            diag_mat - torch.diag(torch.diagonal(diag_mat)), ord="fro"
        ).item()
    )
    if _allow_rotate and off_diag > 1e-11 * math.sqrt(float(r)):
        rot_back = complex(np.exp(-0.7j))
        rot_half = complex(np.exp(0.35j))
        q_rot = _takagi_real_symmetric_unitary(
            rot_back * sym, tol=tol, _allow_rotate=False
        )
        return q_rot * rot_half
    phases = torch.diagonal(diag_mat)
    angles = torch.angle(phases)
    half_phase = torch.exp(0.5j * angles.to(dtype=torch.complex128))
    return o_mat_c * half_phase.unsqueeze(0)


def antiunitary_real_basis(
    cols: Tensor[Any],
    matrix: Tensor[Any],
    *,
    tol: float | None = None,
) -> Tensor[Any]:
    r"""Build an orthonormal basis :math:`V` of ``col(cols)`` satisfying :math:`M V^* = V`.

    Accepts **only** subspaces where the restricted antiunitary squares to
    :math:`+I` (``"real"``). Raises ``ValueError`` for ``"kramers"`` or
    ``"non_scalar"`` actions.
    """
    w, s, aligned_dims, info = _prepare_subspace_antiunitary(
        cols, matrix, tol=tol, fn_name="antiunitary_real_basis"
    )
    if info.classification != "real":
        raise ValueError(
            f"antiunitary_real_basis requires classification='real' (M M* = +I), "
            f"got {info.classification!r}."
        )
    if int(w.shape[1]) == 0:
        return cols
    q = _takagi_real_symmetric_unitary(s)
    v = w @ q
    out = Tensor(data=v, dims=aligned_dims)
    return out.align(0, cols.dims[0]) if aligned_dims[0] != cols.dims[0] else out


def _cgs2_orth(vec: torch.Tensor, basis: list[torch.Tensor]) -> torch.Tensor:
    out = vec
    for _ in range(2):
        for b in basis:
            out = out - (b.conj().dot(out)) * b
    return out


def kramers_canonical_basis(
    cols: Tensor[Any],
    matrix: Tensor[Any],
    *,
    tol: float | None = None,
) -> Tensor[Any]:
    r"""Build a canonical symplectic Kramers basis :math:`V` satisfying :math:`M V^* = V (I_p \otimes (-i\sigma_y))`.

    Accepts **only** even-dimensional subspaces where the restricted antiunitary
    squares to :math:`-I` (``"kramers"``). Pairs follow
    :math:`M u_m^* = v_m`, :math:`M v_m^* = -u_m`, matching
    :func:`build_time_reversal_unitary`.
    """
    w, s, aligned_dims, info = _prepare_subspace_antiunitary(
        cols, matrix, tol=tol, fn_name="kramers_canonical_basis"
    )
    if info.classification != "kramers":
        raise ValueError(
            f"kramers_canonical_basis requires classification='kramers' (M M* = -I), "
            f"got {info.classification!r}."
        )
    r = int(w.shape[1])
    if r == 0:
        return cols
    if r % 2 != 0:
        raise ValueError(
            f"kramers_canonical_basis requires an even subspace dimension, got {r}."
        )
    s_skew = 0.5 * (s - s.T)
    chosen: list[torch.Tensor] = []
    eye_r = torch.eye(r, dtype=torch.complex128, device=w.device)
    for _pair in range(r // 2):
        best_vec: torch.Tensor | None = None
        best_norm = -1.0
        for j in range(r):
            cand = _cgs2_orth(eye_r[:, j], chosen)
            nrm = float(torch.linalg.vector_norm(cand).item())
            if nrm > best_norm:
                best_norm = nrm
                best_vec = cand
        if best_vec is None or best_norm <= 1e-12:
            raise ValueError(
                "Failed to extract a linearly independent Kramers pair vector."
            )
        u_m = best_vec / best_norm
        v_raw = s_skew @ u_m.conj()
        v_orth = _cgs2_orth(v_raw, [*chosen, u_m])
        v_norm = float(torch.linalg.vector_norm(v_orth).item())
        if v_norm <= 1e-12:
            raise ValueError("Kramers partner collapsed during orthogonalization.")
        v_m = v_orth / v_norm
        chosen.append(u_m)
        chosen.append(v_m)
    q = torch.stack(chosen, dim=1)
    v = w @ q
    out = Tensor(data=v, dims=aligned_dims)
    return out.align(0, cols.dims[0]) if aligned_dims[0] != cols.dims[0] else out


# ---------------------------------------------------------------------------
__all__ = [
    "AntiunitaryClass",
    "AntiunitarySquareInfo",
    "MagneticGroupType",
    "MagneticOpr",
    "MagneticPointElement",
    "MagneticPointGroup",
    "PlacedMagneticPointGroup",
    "antiunitary_real_basis",
    "build_time_reversal_unitary",
    "classify_antiunitary_matrix",
    "kramers_canonical_basis",
]
