"""1651 Magnetic Space Group catalog, identification, and exact primitive-cell import.

Powered by the optional ``spglib`` library (BSD-3-Clause) using the Belov-Neronova-Smirnova
(BNS), Opechowski-Guccione (OG), Litvin, and UNI numbering schemes for all 1,651
three-dimensional magnetic space groups (Types I-IV).

Conventional centered settings from ``spglib`` are converted via exact integer
Hermite Normal Form (HNF) reduction of the unitary pure-translation sublattice
into primitive-lattice exact :class:`~qten.pointgroups.magnetic_spacegroup.MagneticSpaceGroup`
instances with verified exact metric compatibility and exact integer translation-defect
associativity.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import sympy as sy
from sympy.matrices.normalforms import hermite_normal_form  # type: ignore[import-untyped]

from ..geometries.boundary import PeriodicBoundary
from ..geometries.spatials import AffineSpace, Lattice, Offset
from .elements import PointGroupElement, PointGroupOpr
from .magnetic import MagneticOpr
from .magnetic_spacegroup import MagneticSpaceGroup, MagneticSpaceGroupType

_TYPE_INT_TO_STR: dict[int, MagneticSpaceGroupType] = {
    1: "I",
    2: "II",
    3: "III",
    4: "IV",
}


def _require_spglib() -> Any:
    try:
        import spglib
    except ImportError as exc:
        raise ImportError(
            "spglib>=2.0 is required for 1651 magnetic space group database queries and "
            "identification. Install it with `pip install spglib`."
        ) from exc
    return spglib


@dataclass(frozen=True)
class MagneticSpaceGroupInfo:
    """Catalog metadata for one of the 1,651 3D magnetic space groups."""

    uni_number: int
    litvin_number: int
    bns_number: str
    og_number: str
    number: int
    group_type: MagneticSpaceGroupType
    family_symbol: str


@lru_cache(maxsize=1)
def _family_symbols_by_number() -> dict[int, str]:
    """Map Fedorov space group numbers 1..230 to international short symbols."""
    spglib = _require_spglib()
    symbols: dict[int, str] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"spglib\..*"
        )
        for hall in range(1, 531):
            sg_type = spglib.get_spacegroup_type(hall)
            if sg_type is not None and sg_type.number not in symbols:
                symbols[int(sg_type.number)] = str(sg_type.international_short)
                if len(symbols) == 230:
                    break
    return symbols


@lru_cache(maxsize=1)
def _all_catalog_entries() -> tuple[MagneticSpaceGroupInfo, ...]:
    spglib = _require_spglib()
    fam_syms = _family_symbols_by_number()
    entries: list[MagneticSpaceGroupInfo] = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"spglib\..*"
        )
        for uni in range(1, 1652):
            raw = spglib.get_magnetic_spacegroup_type(uni)
            if raw is None:
                raise RuntimeError(f"spglib returned None for UNI number {uni}.")
            num = int(raw.number)
            entries.append(
                MagneticSpaceGroupInfo(
                    uni_number=int(raw.uni_number),
                    litvin_number=int(raw.litvin_number),
                    bns_number=str(raw.bns_number),
                    og_number=str(raw.og_number),
                    number=num,
                    group_type=_TYPE_INT_TO_STR[int(raw.type)],
                    family_symbol=fam_syms.get(num, f"SG{num}"),
                )
            )
    return tuple(entries)


@lru_cache(maxsize=1)
def _catalog_lookup_maps() -> tuple[
    dict[int, MagneticSpaceGroupInfo],
    dict[str, MagneticSpaceGroupInfo],
    dict[str, MagneticSpaceGroupInfo],
    dict[int, MagneticSpaceGroupInfo],
]:
    entries = _all_catalog_entries()
    by_uni = {e.uni_number: e for e in entries}
    by_bns = {e.bns_number: e for e in entries}
    by_og = {e.og_number: e for e in entries}
    by_litvin = {e.litvin_number: e for e in entries}
    return by_uni, by_bns, by_og, by_litvin


def list_magnetic_spacegroups(
    *,
    group_type: MagneticSpaceGroupType | None = None,
    number: int | None = None,
) -> tuple[MagneticSpaceGroupInfo, ...]:
    """List magnetic space groups from the 1,651-entry catalog with optional filters."""
    entries = _all_catalog_entries()
    if group_type is not None:
        if group_type not in ("I", "II", "III", "IV"):
            raise ValueError(
                f"group_type must be one of 'I', 'II', 'III', 'IV', got {group_type!r}."
            )
        entries = tuple(e for e in entries if e.group_type == group_type)
    if number is not None:
        if isinstance(number, bool) or not (1 <= int(number) <= 230):
            raise ValueError(
                f"Fedorov space group number must be in 1..230, got {number!r}."
            )
        n_int = int(number)
        entries = tuple(e for e in entries if e.number == n_int)
    return entries


def lookup_magnetic_spacegroup(query: int | str) -> MagneticSpaceGroupInfo:
    """Look up a 3D magnetic space group by UNI, BNS, OG, or Litvin identifier.

    Accepted formats:
    - ``int`` in ``1..1651``: UNI number
    - ``"UNI:<n>"`` or bare digits ``"<n>"``: UNI number
    - ``"BNS:<sg>.<sub >"`` or bare ``"<sg>.<sub>"`` (e.g. ``"230.149"``): BNS number
    - ``"OG:<sg>.<t>.<lit>"`` or bare ``"<sg>.<t>.<lit>"`` (e.g. ``"230.5.1651"``): OG number
    - ``"LITVIN:<n>"``: Litvin number
    """
    by_uni, by_bns, by_og, by_litvin = _catalog_lookup_maps()
    if isinstance(query, bool):
        raise TypeError("query cannot be a bool.")
    if isinstance(query, int):
        info = by_uni.get(query)
        if info is None:
            raise KeyError(f"UNI number {query} out of range (expected 1..1651).")
        return info
    if not isinstance(query, str):
        raise TypeError(f"query must be int or str, got {type(query).__name__}.")

    q = query.strip()
    if not q:
        raise ValueError("query string cannot be empty.")
    upper = q.upper()
    if upper.startswith("UNI:"):
        val = int(q[4:].strip())
        if val not in by_uni:
            raise KeyError(f"Unknown UNI magnetic space group {query!r}.")
        return by_uni[val]
    if upper.startswith("LITVIN:"):
        val = int(q[7:].strip())
        if val not in by_litvin:
            raise KeyError(f"Unknown Litvin magnetic space group {query!r}.")
        return by_litvin[val]
    if upper.startswith("BNS:"):
        key = q[4:].strip()
        if key not in by_bns:
            raise KeyError(f"Unknown BNS magnetic space group {query!r}.")
        return by_bns[key]
    if upper.startswith("OG:"):
        key = q[3:].strip()
        if key not in by_og:
            raise KeyError(f"Unknown OG magnetic space group {query!r}.")
        return by_og[key]

    if q in by_bns:
        return by_bns[q]
    if q in by_og:
        return by_og[q]
    if q.isdigit():
        val = int(q)
        if val in by_uni:
            return by_uni[val]
    raise KeyError(
        f"Unrecognized magnetic space group identifier {query!r}; expected UNI (1..1651), "
        "BNS ('sg.sub'), OG ('sg.t.litvin'), or prefixed 'UNI:'/'BNS:'/'OG:'/'LITVIN:'."
    )


def _exact_rational_from_spglib_translation(x: float) -> sy.Rational:
    frac = Fraction(float(x)).limit_denominator(24)
    if abs(float(frac) - float(x)) > 1e-10:
        raise ValueError(
            f"spglib translation coordinate {x!r} is not a crystallographic rational (denom<=24)."
        )
    return sy.Rational(frac.numerator, frac.denominator)


def _exact_primitive_transform(
    rotations: np.ndarray,
    translations: np.ndarray,
    time_reversals: np.ndarray,
) -> sy.ImmutableDenseMatrix:
    """Compute exact rational 3x3 change-of-basis ``P`` from conventional to primitive unitary lattice."""
    eye3 = np.eye(3, dtype=np.int64)
    pure_u_trans: list[list[sy.Rational]] = []
    for i in range(len(rotations)):
        if int(time_reversals[i]) == 0 and np.array_equal(rotations[i], eye3):
            pure_u_trans.append(
                [
                    _exact_rational_from_spglib_translation(float(v))
                    for v in translations[i]
                ]
            )

    if len(pure_u_trans) <= 1:
        return sy.ImmutableDenseMatrix(sy.eye(3))

    # Common denominator across all pure unitary centering translations.
    denom = 1
    for vec in pure_u_trans:
        for val in vec:
            denom = int(sy.ilcm(denom, int(val.q)))

    cols: list[list[int]] = [
        [denom, 0, 0],
        [0, denom, 0],
        [0, 0, denom],
    ]
    for vec in pure_u_trans:
        cols.append([int(val * denom) for val in vec])

    mat = sy.Matrix(cols).T
    hnf = hermite_normal_form(mat)
    if hnf.shape != (3, 3):
        raise RuntimeError(
            f"Expected 3x3 HNF for 3D centering lattice, got shape {hnf.shape}."
        )
    p_mat = sy.ImmutableDenseMatrix(hnf / sy.Integer(denom))
    if sy.simplify(p_mat.det()) == 0:
        raise RuntimeError("Degenerate primitive-lattice transform produced by HNF.")
    # Ensure positive orientation det(P) > 0.
    if sy.simplify(p_mat.det()) < 0:
        p_mut = p_mat.as_mutable()
        p_mut.col_swap(0, 1)
        p_mat = sy.ImmutableDenseMatrix(p_mut)
    return p_mat


def _exact_compatible_conventional_basis(
    rotations: np.ndarray,
) -> sy.ImmutableDenseMatrix:
    """Construct an exact 3x3 Cartesian conventional basis ``B_conv`` invariant under all rotations."""
    unique_rots: dict[tuple[int, ...], sy.Matrix] = {}
    for rot in rotations:
        key = tuple(int(v) for v in rot.ravel())
        if key not in unique_rots:
            unique_rots[key] = sy.Matrix([[int(v) for v in row] for row in rot])

    metric = sy.zeros(3, 3)
    for r_mat in unique_rots.values():
        metric += r_mat.T @ r_mat
    metric = sy.simplify(metric / sy.Integer(len(unique_rots)))

    # Standard clean unit-length normalization for the two canonical crystallographic metrics:
    # 1) Cubic / tetragonal / orthorhombic / monoclinic / triclinic -> I_3
    if metric == sy.eye(3):
        return sy.ImmutableDenseMatrix(sy.eye(3))
    # 2) Standard hexagonal metric (4/3, -2/3, 0; -2/3, 4/3, 0; 0, 0, 1) -> unit in-plane vectors
    hex_raw = sy.Matrix(
        [
            [sy.Rational(4, 3), sy.Rational(-2, 3), sy.Integer(0)],
            [sy.Rational(-2, 3), sy.Rational(4, 3), sy.Integer(0)],
            [sy.Integer(0), sy.Integer(0), sy.Integer(1)],
        ]
    )
    if metric == hex_raw:
        return sy.ImmutableDenseMatrix(
            [
                [sy.Integer(1), sy.Rational(-1, 2), sy.Integer(0)],
                [sy.Integer(0), sy.sqrt(3) / sy.Integer(2), sy.Integer(0)],
                [sy.Integer(0), sy.Integer(0), sy.Integer(1)],
            ]
        )
    # 3) General exact setting (e.g. non-standard hall_number): exact Cholesky factor B^T B = G.
    chol_upper = sy.simplify(metric.cholesky(hermitian=False).T)
    return sy.ImmutableDenseMatrix(chol_upper)


def _verify_fedorov_consistency(
    spglib: Any,
    rots: np.ndarray,
    trans: np.ndarray,
    trs: np.ndarray,
    info: MagneticSpaceGroupInfo,
    *,
    context: str,
) -> None:
    """Verify unitary (Types I/II/IV) or family (Type III) Fedorov number matches ``info.number``."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"spglib\..*"
        )
        if info.group_type in ("I", "II", "IV"):
            u_mask = trs == 0
            u_rots = rots[u_mask]
            u_trans = trans[u_mask]
            fed = spglib.get_spacegroup_type_from_symmetry(u_rots, u_trans)
            role = "unitary subgroup"
        else:
            fed = spglib.get_spacegroup_type_from_symmetry(rots, trans)
            role = "family space group"
    if fed is None or int(fed.number) != info.number:
        got = None if fed is None else f"SG {fed.number} ({fed.international_short})"
        raise ValueError(
            f"{context}: Fedorov {role} {got!r} does not match expected "
            f"SG {info.number} ({info.family_symbol}) for UNI={info.uni_number} "
            f"(BNS {info.bns_number})."
        )


def magnetic_spacegroup_database_conversion(
    query: int | str,
    lattice: Lattice | AffineSpace | None = None,
    *,
    hall_number: int = 0,
    shape: tuple[int, int, int] = (2, 2, 2),
    unit_cell: Mapping[str, sy.ImmutableDenseMatrix] | None = None,
    canonicalize: bool = True,
    spin: str = "electron",
    verify: bool = True,
) -> tuple[MagneticSpaceGroup, MagneticSpaceGroupInfo, sy.ImmutableDenseMatrix]:
    """Load one of the 1,651 3D magnetic space groups as an exact primitive :class:`MagneticSpaceGroup`.

    Returns ``(group, info, P)`` where ``P`` is the exact rational ``3x3``
    change-of-basis matrix from the ``spglib`` conventional cell to the
    primitive unitary cell (``B_prim = B_conv @ P``, ``r_prim = P^{-1} r_conv``).
    For primitive space groups, ``P = I_3``.

    Parameters
    ----------
    query : int | str
        UNI (``1..1651``), BNS (e.g. ``"230.149"``), OG (e.g. ``"230.5.1651"``),
        or Litvin identifier.
    lattice : Lattice | AffineSpace | None, optional
        Caller-supplied exact primitive 3D lattice or affine frame. If ``None``,
        an exact metric-compatible primitive :class:`~qten.geometries.spatials.Lattice`
        is constructed automatically.
    hall_number : int, default 0
        Optional Hall setting passed to ``spglib.get_magnetic_symmetry_from_database``.
    shape : tuple[int, int, int], default (2, 2, 2)
        Default finite lattice shape used when ``lattice is None``.
    unit_cell : Mapping[str, sympy.ImmutableDenseMatrix] | None, optional
        Default unit-cell site map used when ``lattice is None`` (defaults to a
        single origin site).
    canonicalize : bool, default True
        Whether to canonicalize fractional translations into ``[0, 1)^3``.
    spin : str, default "electron"
        Spin species attached to the generated point-group elements.
    """
    spglib = _require_spglib()
    info = lookup_magnetic_spacegroup(query)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"spglib\..*"
        )
        sym = spglib.get_magnetic_symmetry_from_database(
            info.uni_number, hall_number=int(hall_number)
        )
    if sym is None:
        raise ValueError(
            f"spglib database returned no symmetry operations for UNI={info.uni_number}, "
            f"hall_number={hall_number}."
        )

    rots = np.asarray(sym["rotations"], dtype=np.int64)
    trans = np.asarray(sym["translations"], dtype=np.float64)
    trs = np.asarray(sym["time_reversals"], dtype=np.int64)
    if verify:
        _verify_fedorov_consistency(
            spglib,
            rots,
            trans,
            trs,
            info,
            context=f"spglib database entry UNI={info.uni_number} is corrupted",
        )

    p_mat = _exact_primitive_transform(rots, trans, trs)
    p_inv = sy.ImmutableDenseMatrix(sy.simplify(p_mat.inv()))

    if lattice is None:
        b_conv = _exact_compatible_conventional_basis(rots)
        b_prim = sy.ImmutableDenseMatrix(sy.simplify(b_conv @ p_mat))
        uc = (
            dict(unit_cell)
            if unit_cell is not None
            else {"origin": sy.ImmutableDenseMatrix([[0], [0], [0]])}
        )
        target_space: Lattice | AffineSpace = Lattice(
            basis=b_prim,
            boundaries=PeriodicBoundary(
                sy.ImmutableDenseMatrix.diag(*(int(s) for s in shape))
            ),
            unit_cell=uc,
        )
        frame = AffineSpace(basis=b_prim)
    elif isinstance(lattice, Lattice):
        target_space = lattice
        frame = AffineSpace(basis=lattice.basis)
        b_prim = sy.ImmutableDenseMatrix(lattice.basis)
    elif isinstance(lattice, AffineSpace):
        target_space = lattice
        frame = lattice
        b_prim = sy.ImmutableDenseMatrix(lattice.basis)
    else:
        raise TypeError(
            f"lattice must be Lattice, AffineSpace, or None, got {type(lattice).__name__}."
        )

    if b_prim.shape != (3, 3):
        raise ValueError(
            f"3D magnetic space group database requires a 3D lattice, got basis shape {b_prim.shape}."
        )
    b_prim_inv = sy.ImmutableDenseMatrix(sy.simplify(b_prim.inv()))

    axes = sy.symbols("x y z")
    seen: set[tuple[tuple[int, ...], tuple[sy.Rational, ...], bool]] = set()
    ops: list[MagneticOpr] = []
    for r_arr, tau_arr, tr_flag in zip(rots, trans, trs, strict=True):
        r_conv = sy.Matrix([[int(v) for v in row] for row in r_arr])
        r_prim = sy.ImmutableDenseMatrix(sy.simplify(p_inv @ r_conv @ p_mat))
        r_ints: list[int] = []
        for entry in r_prim:
            if not entry.is_integer:
                raise RuntimeError(
                    f"Primitive-cell rotation is not integer-valued for UNI={info.uni_number}: {r_prim}"
                )
            r_ints.append(int(entry))

        tau_conv = sy.Matrix(
            [[_exact_rational_from_spglib_translation(float(v))] for v in tau_arr]
        )
        tau_prim_raw = sy.ImmutableDenseMatrix(sy.simplify(p_inv @ tau_conv))
        tau_prim = sy.ImmutableDenseMatrix(
            [[entry - sy.floor(entry)] for entry in tau_prim_raw]
        )
        anti = bool(int(tr_flag) != 0)
        key = (tuple(r_ints), tuple(sy.Rational(entry) for entry in tau_prim), anti)
        if key in seen:
            continue
        seen.add(key)

        r_cart = sy.ImmutableDenseMatrix(sy.simplify(b_prim @ r_prim @ b_prim_inv))
        pg_elem = PointGroupElement(
            irrep=r_prim,
            axes=axes,
            rotation3=r_cart,
            spin=spin,
        )
        opr = PointGroupOpr._from_parts(pg_elem, Offset(rep=tau_prim, space=frame))  # type: ignore[attr-defined]
        ops.append(MagneticOpr(opr=opr, antiunitary=anti))

    group = MagneticSpaceGroup.from_operations(
        target_space,
        ops,
        canonicalize=canonicalize,
        symbol=f"BNS:{info.bns_number}",
    )
    return group, info, p_mat


def magnetic_spacegroup_from_database(
    query: int | str,
    lattice: Lattice | AffineSpace | None = None,
    *,
    hall_number: int = 0,
    shape: tuple[int, int, int] = (2, 2, 2),
    unit_cell: Mapping[str, sy.ImmutableDenseMatrix] | None = None,
    canonicalize: bool = True,
    spin: str = "electron",
    verify: bool = True,
) -> MagneticSpaceGroup:
    """Convenience wrapper returning the exact primitive :class:`MagneticSpaceGroup` for ``query``."""
    group, _info, _p = magnetic_spacegroup_database_conversion(
        query,
        lattice=lattice,
        hall_number=hall_number,
        shape=shape,
        unit_cell=unit_cell,
        canonicalize=canonicalize,
        spin=spin,
        verify=verify,
    )
    return group


def _group_invariant_signature(
    group: MagneticSpaceGroup,
) -> tuple[Any, ...]:
    """Compute a GL(3, Z) basis-change and origin-shift invariant structural signature."""
    sg = group.canonicalize()
    dim = sg.dim
    eye = sy.eye(dim)
    mul = sg.mul_table
    ident = sg.identity_index

    op_sigs: list[tuple[int, int, int, int, bool, int]] = []
    for g_idx in range(sg.order):
        r_np = sg.direct_matrices[g_idx]
        det_r = int(round(float(np.linalg.det(r_np.astype(np.float64)))))
        tr_r = int(np.trace(r_np))

        r_sy = sy.Matrix(sg.operations[g_idx].opr.g.irrep)
        r_pow = eye
        r_sum = sy.zeros(dim, dim)
        lin_order = 0
        for k in range(1, 13):
            r_sum = r_sum + r_pow
            r_pow = r_pow @ r_sy
            if r_pow == eye:
                lin_order = k
                break
        if lin_order == 0:
            raise RuntimeError(
                f"Operation #{g_idx} has non-crystallographic linear order."
            )

        # Quotient-group order in G / T.
        cur = g_idx
        q_order = 1
        while cur != ident and q_order <= sg.order:
            cur = int(mul[cur, g_idx])
            q_order += 1

        # Intrinsic nonsymmorphic translation tau_int = (1/m) sum_{k=0}^{m-1} R^k tau (mod Z^d).
        # Strictly invariant under origin shifts tau' = tau + (R - I) s, and its additive
        # order in Q^d / Z^d is strictly invariant under GL(d, Z) primitive basis changes.
        tau_sy = sy.Matrix(sg.translations_exact[g_idx])
        tau_int = (r_sum @ tau_sy) / sy.Integer(lin_order)
        intr_order = 1
        for ax in range(dim):
            entry = sy.simplify(tau_int[ax, 0])
            frac = sy.simplify(entry - sy.floor(entry))
            rat = sy.Rational(frac)
            intr_order = math.lcm(intr_order, int(rat.q))

        anti = bool(sg.operations[g_idx].antiunitary)
        op_sigs.append((det_r, tr_r, lin_order, q_order, anti, intr_order))

    op_sigs.sort()
    return (
        sg.group_type,
        sg.order,
        len(sg.unitary_indices),
        len(sg.antiunitary_indices),
        sg.anti_translation is not None,
        tuple(op_sigs),
    )


@lru_cache(maxsize=256)
def _database_invariant_signature(uni_number: int) -> tuple[Any, ...]:
    sg_ref = magnetic_spacegroup_from_database(int(uni_number))
    return _group_invariant_signature(sg_ref)


def identify_magnetic_spacegroup(
    group: MagneticSpaceGroup,
    *,
    symprec: float = 1e-5,
    use_lattice: bool = False,
    verify: bool = True,
) -> MagneticSpaceGroupInfo:
    """Identify the BNS / OG / UNI magnetic space group type of a 3D :class:`MagneticSpaceGroup`.

    Notes
    -----
    Delegates to ``spglib.get_magnetic_spacegroup_type_from_symmetry`` on the
    canonical primitive operations. When ``verify=True`` (the default), the
    returned candidate is cross-checked against the exact database entry using
    basis- and origin-shift-invariant group invariants (magnetic type, quotient
    order, unitary/antiunitary structure, and intrinsic nonsymmorphic shift
    orders), raising :class:`ValueError` instead of returning a silently
    misidentified group (such as upstream ``spglib 2.7.0`` defects on space
    group 37 Type-IV entries UNI 282-284).
    """
    spglib = _require_spglib()
    if not isinstance(group, MagneticSpaceGroup):
        raise TypeError(
            f"group must be MagneticSpaceGroup, got {type(group).__name__}."
        )
    if group.dim != 3:
        raise ValueError(
            f"3D magnetic space group identification requires dim == 3, got dim == {group.dim}."
        )
    if not np.isfinite(symprec) or symprec <= 0.0:
        raise ValueError(f"symprec must be finite and positive, got {symprec!r}.")

    sg_can = group.canonicalize()
    rotations = np.stack(sg_can.direct_matrices, axis=0).astype(np.int32, copy=False)
    translations = np.array(
        [
            [float(complex(sy.N(tau[ax, 0], 30)).real) for ax in range(3)]
            for tau in sg_can.translations_exact
        ],
        dtype=np.float64,
    )
    time_reversals = np.array(
        [1 if op.antiunitary else 0 for op in sg_can.operations],
        dtype=np.int32,
    )

    kwargs: dict[str, Any] = {"symprec": float(symprec)}
    if use_lattice:
        b_np = np.array(
            [
                [
                    float(complex(sy.N(sg_can.frame.basis[i, j], 30)).real)
                    for j in range(3)
                ]
                for i in range(3)
            ],
            dtype=np.float64,
        )
        kwargs["lattice"] = b_np.T

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"spglib\..*"
        )
        raw = spglib.get_magnetic_spacegroup_type_from_symmetry(
            rotations, translations, time_reversals, **kwargs
        )
    if raw is None:
        raise ValueError(
            "spglib could not identify a matching 3D magnetic space group for the given operations."
        )
    info = lookup_magnetic_spacegroup(int(raw.uni_number))
    if verify:
        if info.group_type != sg_can.group_type:
            raise ValueError(
                f"spglib candidate UNI={info.uni_number} (BNS {info.bns_number}) has magnetic "
                f"type {info.group_type!r}, conflicting with input group type {sg_can.group_type!r}."
            )
        _verify_fedorov_consistency(
            spglib,
            rotations,
            translations,
            time_reversals,
            info,
            context="spglib identification mismatch",
        )
        sig_in = _group_invariant_signature(sg_can)
        sig_db = _database_invariant_signature(info.uni_number)
        if sig_in != sig_db:
            raise ValueError(
                f"spglib returned inconsistent candidate UNI={info.uni_number} "
                f"(BNS {info.bns_number}, SG {info.number}) whose exact nonsymmorphic/group "
                "invariants do not match the input MagneticSpaceGroup (refusing silent misidentification)."
            )
    return info


def transform_conventional_positions(
    positions: Sequence[Sequence[int | sy.Expr] | sy.MatrixBase],
    primitive_transform: sy.MatrixBase,
    *,
    fold_to_unit_cell: bool = True,
) -> tuple[sy.ImmutableDenseMatrix, ...]:
    r"""Convert conventional fractional positions :math:`r_{\mathrm{conv}}` to primitive coordinates :math:`P^{-1} r_{\mathrm{conv}}`."""
    p_inv = sy.ImmutableDenseMatrix(sy.simplify(sy.Matrix(primitive_transform).inv()))
    out: list[sy.ImmutableDenseMatrix] = []
    for pos in positions:
        vec = (
            sy.Matrix(pos)
            if isinstance(pos, sy.MatrixBase)
            else sy.Matrix([[sy.sympify(v)] for v in pos])
        )
        if vec.shape == (1, p_inv.cols):
            vec = vec.T
        if vec.shape != (p_inv.cols, 1):
            raise ValueError(
                f"Expected position of length {p_inv.cols}, got shape {vec.shape}."
            )
        r_prim = sy.ImmutableDenseMatrix(sy.simplify(p_inv @ vec))
        if fold_to_unit_cell:
            r_prim = sy.ImmutableDenseMatrix([[x - sy.floor(x)] for x in r_prim])
        out.append(r_prim)
    return tuple(out)


__all__ = [
    "MagneticSpaceGroupInfo",
    "identify_magnetic_spacegroup",
    "list_magnetic_spacegroups",
    "lookup_magnetic_spacegroup",
    "magnetic_spacegroup_database_conversion",
    "magnetic_spacegroup_from_database",
    "transform_conventional_positions",
]
