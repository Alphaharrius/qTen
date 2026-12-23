r"""Projective character tables from a group's own \(SU(2)\) section.

Ordinary Bilbao class tables stay packaged. Spinor characters are computed
from QTen's principal lift so they match
\(D(g)=D_{\mathrm{orb}}(g)\otimes u(g)\).

The lifts define a 2-cocycle
\(u(g)u(h)=\omega(g,h)\,u(gh)\), \(\omega(g,h)\in\{\pm 1\}\). The hat group
of order \(2|G|\) is the central extension with product
\((\eta,g)(\zeta,h)=(\eta\zeta\,\omega(g,h),\,gh)\). Linear irreps of the
hat group with \(\chi(-1)=-\chi(1)\) are the projective spinor irreps of
\(G\). A conjugacy class of \(G\) is \(\omega\)-regular when \(\chi\) is
constant on it; otherwise the class average is written as \(0\) and
projectors use the element-wise hat-table section instead.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Sequence, cast

import numpy as np
import sympy as sy

from ..phys.spin import su2_numeric

if TYPE_CHECKING:
    from .finite import FinitePointGroup


_ATOL = 1e-8


def _identity_index(mult: np.ndarray) -> int:
    order = int(mult.shape[0])
    for index in range(order):
        if np.array_equal(mult[index], np.arange(order)):
            return index
    raise ValueError("Multiplication table has no identity.")


def _inverses(mult: np.ndarray, identity: int) -> np.ndarray:
    order = int(mult.shape[0])
    inverses = np.empty(order, dtype=int)
    for index in range(order):
        matches = np.flatnonzero(mult[index] == identity)
        if matches.size != 1:
            raise ValueError("Multiplication table is not a group.")
        inverses[index] = int(matches[0])
    return inverses


def _conjugacy_classes(
    mult: np.ndarray, inverses: np.ndarray, identity: int
) -> list[list[int]]:
    order = int(mult.shape[0])
    unused = set(range(order))
    classes: list[list[int]] = []
    while unused:
        seed = min(unused)
        members: set[int] = set()
        for conjugator in range(order):
            conjugated = int(mult[int(mult[conjugator, seed]), inverses[conjugator]])
            members.add(conjugated)
        classes.append(sorted(members))
        unused -= members
    classes.sort(key=lambda items: (0 if identity in items else 1, items[0]))
    return classes


def _class_structure_constants(
    mult: np.ndarray, classes: list[list[int]]
) -> np.ndarray:
    class_of = np.empty(mult.shape[0], dtype=int)
    for class_index, members in enumerate(classes):
        for element in members:
            class_of[element] = class_index
    n_class = len(classes)
    structure = np.zeros((n_class, n_class, n_class), dtype=int)
    for left_index, left_class in enumerate(classes):
        for right_index, right_class in enumerate(classes):
            counts = np.zeros(n_class, dtype=int)
            for left in left_class:
                for right in right_class:
                    counts[class_of[int(mult[left, right])]] += 1
            for class_index, members in enumerate(classes):
                size = len(members)
                if counts[class_index] % size:
                    raise ValueError(
                        "Class-algebra structure constants are not integral."
                    )
                structure[left_index, right_index, class_index] = int(
                    counts[class_index] // size
                )
    return structure


def _split_eigenspaces(
    matrices: list[np.ndarray],
    space: np.ndarray,
    *,
    atol: float = _ATOL,
) -> list[np.ndarray]:
    """Split an invariant subspace into simultaneous eigenspaces of `matrices`.

    `space` holds a (possibly non-orthogonal) column basis. Class-algebra
    matrices are real but not Hermitian, so the restriction is obtained by
    least squares rather than a Hermitian projection.
    """
    if space.shape[1] == 1:
        return [space]
    remaining = [space]
    for matrix in matrices:
        split: list[np.ndarray] = []
        for block in remaining:
            restricted, *_ = np.linalg.lstsq(block, matrix @ block, rcond=None)
            values, vectors = np.linalg.eig(restricted)
            used = np.zeros(values.size, dtype=bool)
            for index, value in enumerate(values):
                if used[index]:
                    continue
                mask = np.abs(values - value) <= atol
                used |= mask
                split.append(block @ vectors[:, mask])
        remaining = split
    return remaining


def character_table(mult: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    """Return irreducible characters on conjugacy classes of a finite group.

    Parameters
    ----------
    mult
        Square multiplication table, ``mult[i, j]`` is the index of ``g_i g_j``.

    Returns
    -------
    characters, classes
        ``characters[mu, k]`` is ``χ^μ(C_k)``. The identity class is first.
        Each class is a sorted list of element indices.
    """
    identity = _identity_index(mult)
    inverses = _inverses(mult, identity)
    classes = _conjugacy_classes(mult, inverses, identity)
    structure = _class_structure_constants(mult, classes)
    n_class = len(classes)
    sizes = np.asarray([len(members) for members in classes], dtype=float)
    order = float(mult.shape[0])

    # Left multiplication: (T_r)_{t,s} = N_{r s t} for C_r C_s = sum_t N_rst C_t.
    class_matrices = [structure[index].T.astype(complex) for index in range(n_class)]
    spaces: list[np.ndarray] | None = None
    zero = np.zeros((n_class, n_class), dtype=complex)
    combos = [
        sum(
            (
                complex(index + 1, (index + 1) * (index + 2)) * matrix
                for index, matrix in enumerate(class_matrices)
            ),
            zero,
        )
    ]
    for seed in range(16):
        rng = np.random.default_rng(seed)
        combos.append(
            sum(
                (
                    complex(rng.normal(), rng.normal()) * matrix
                    for matrix in class_matrices
                ),
                zero,
            )
        )
    for combo in combos:
        _, vectors = np.linalg.eig(combo)
        candidate = _split_eigenspaces(class_matrices, vectors)
        if len(candidate) == n_class and all(
            space.shape[1] == 1 for space in candidate
        ):
            spaces = candidate
            break
    if spaces is None:
        raise ValueError("Failed to split the class algebra into irreps.")

    rows: list[np.ndarray] = []
    for space in spaces:
        if space.shape[1] != 1:
            raise ValueError("Class-algebra eigenspace is not one-dimensional.")
        vector = space[:, 0]
        # Eigenvalues λ_r = |C_r| χ_r / χ(1). Read them from T_r v = λ_r v.
        lambdas = np.empty(n_class, dtype=complex)
        for index, matrix in enumerate(class_matrices):
            image = matrix @ vector
            denom = np.vdot(vector, vector)
            if abs(denom) <= _ATOL:
                raise ValueError("Class-algebra eigenvector vanished.")
            lambdas[index] = np.vdot(vector, image) / denom
            if np.max(np.abs(image - lambdas[index] * vector)) > 1e-6:
                raise ValueError("Class-algebra vector is not an eigenvector.")
        # λ_r = |C_r| χ_r / χ(1)  ⇒  ∑_r |λ_r|² / |C_r| = |G| / d².
        denom = float(np.sum(np.abs(lambdas) ** 2 / sizes).real)
        if denom <= _ATOL:
            raise ValueError("Could not normalize an irreducible character.")
        dim = abs(order / denom) ** 0.5
        dim_int = int(round(dim))
        if abs(dim - dim_int) > 1e-6:
            raise ValueError(f"Non-integral irrep dimension {dim}.")
        characters = lambdas * dim_int / sizes
        # Identity class must be the positive dimension.
        if abs(characters[0] + dim_int) < abs(characters[0] - dim_int):
            characters = -characters
        characters[0] = dim_int
        rows.append(characters)

    table = np.vstack(rows)
    gram = (table * sizes) @ table.conj().T / order
    if not np.allclose(gram, np.eye(len(rows)), rtol=0.0, atol=1e-6):
        raise ValueError("Computed characters are not class-orthogonal.")
    if int(round(float(np.sum(np.abs(table[:, 0]) ** 2).real))) != int(order):
        raise ValueError("Computed irrep dimensions do not satisfy sum(dim^2)=|G|.")
    order_index = np.lexsort(
        (np.round(table[:, 0].real, 6), np.round(np.abs(table).sum(axis=1), 6))
    )
    return table[order_index], classes


def _group_multiplication_table(group: FinitePointGroup) -> np.ndarray:
    from .elements import PointGroupElement, element_identity_key

    elements = group.elements()
    index = {element_identity_key(element): i for i, element in enumerate(elements)}
    order = len(elements)
    table = np.empty((order, order), dtype=int)
    for i, left in enumerate(elements):
        for j, right in enumerate(elements):
            product = cast(PointGroupElement, left @ right)
            table[i, j] = index[element_identity_key(product)]
    return table


def factor_system_and_lifts(
    group: FinitePointGroup,
) -> tuple[np.ndarray, list[list[list[complex]]]]:
    r"""Return \(\omega(g,h)\) and the numeric \(SU(2)\) lifts in ``elements()`` order.

    The integer matrix satisfies
    \(u(g_i)u(g_j)=\omega_{ij}\,u(g_i g_j)\) with \(\omega_{ij}\in\{\pm 1\}\).
    """
    elements = group.elements()
    lifts = [su2_numeric(element) for element in elements]
    mult = _group_multiplication_table(group)
    order = len(elements)
    omega = np.ones((order, order), dtype=int)
    for i in range(order):
        for j in range(order):
            k = int(mult[i, j])
            product = np.asarray(lifts[i], dtype=complex) @ np.asarray(
                lifts[j], dtype=complex
            )
            target = np.asarray(lifts[k], dtype=complex)
            overlap = complex(np.vdot(target.reshape(-1), product.reshape(-1)) / 2)
            sign = 1 if overlap.real >= 0 else -1
            if abs(abs(overlap) - 1) > 1e-6:
                raise ValueError(
                    "SU(2) lifts are not a section of the point group "
                    f"{group.symbol or '<anonymous>'}."
                )
            omega[i, j] = sign
    return omega, lifts


def _extension_multiplication(mult: np.ndarray, omega: np.ndarray) -> np.ndarray:
    order = int(mult.shape[0])
    hat = np.empty((2 * order, 2 * order), dtype=int)
    for left in range(2 * order):
        left_sign = 1 if left < order else -1
        left_el = left if left < order else left - order
        for right in range(2 * order):
            right_sign = 1 if right < order else -1
            right_el = right if right < order else right - order
            product = int(mult[left_el, right_el])
            sign = left_sign * right_sign * int(omega[left_el, right_el])
            hat[left, right] = product if sign > 0 else product + order
    return hat


def _encode_class_character(value: complex) -> int | float | list[float]:
    if abs(value.imag) < 1e-8:
        real = float(value.real)
        nearest = round(real)
        if abs(real - nearest) < 1e-8:
            return int(nearest)
        return real
    return [round(float(value.real), 12), round(float(value.imag), 12)]


def parse_class_character(value: Any) -> complex:
    """Decode a packaged class character (int, float, or [re, im])."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return complex(float(value[0]), float(value[1]))
    return complex(float(sy.N(value)))


_GAMMA = "\u0393"
_GAMMA_LABEL_RE = re.compile(rf"^{_GAMMA}(\d+)(?:\^([+-]))?$")


def _format_gamma(index: int, parity: str | None = None) -> str:
    label = f"{_GAMMA}{index}"
    if parity:
        return f"{label}^{parity}"
    return label


def _parse_gamma_label(label: str) -> tuple[int, str | None] | None:
    match = _GAMMA_LABEL_RE.match(label.strip())
    if not match:
        return None
    return int(match.group(1)), match.group(2)


def _ordinary_gamma_extent(irreps: dict[str, Any]) -> tuple[int, bool]:
    max_index = 0
    has_parity = False
    for row in irreps.values():
        parsed = _parse_gamma_label(str(row.get("bilbao_label") or ""))
        if parsed is None:
            continue
        max_index = max(max_index, parsed[0])
        if parsed[1]:
            has_parity = True
    return max_index, has_parity


def _is_proper_class(label: str) -> bool:
    return not (label.startswith("m") or label.startswith("-"))


def _row_chi(row: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [parse_class_character(value) for value in row["characters"]],
        dtype=complex,
    )


def _canonical_row_order(rows: Sequence[np.ndarray], identity: int) -> list[int]:
    """Order irreps by dimension, then by their characters (largest first).

    Rows straight from ``character_table`` are only ordered up to ties, and
    tie order follows LAPACK eigenvectors. Distinct irreps never share every
    entry, so this key makes the ``spinor_k`` / ``irrep_k`` names reproducible.
    """

    def key(index: int) -> tuple[Any, ...]:
        row = rows[index]
        return (round(float(row[identity].real)),) + tuple(
            (-round(float(value.real), 8), -round(float(value.imag), 8))
            for value in row
        )

    return sorted(range(len(rows)), key=key)


def _chi_sort_key(chi: np.ndarray) -> tuple[Any, ...]:
    return (round(float(chi[0].real)),) + tuple(
        (-round(float(value.real), 10), -round(float(value.imag), 10)) for value in chi
    )


def _row_name_index(name: str) -> int:
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _expr_int(value: sy.Expr) -> int | None:
    simplified = sy.simplify(value)
    if simplified.is_integer:
        return int(simplified)
    return None


def _live_class_label(
    *,
    matrix: sy.ImmutableDenseMatrix,
    order: int,
    class_index: int,
    is_identity: bool,
) -> str:
    """Name a generated conjugacy class so Koster pairing can see inversion."""
    if is_identity:
        return "1"
    dim = matrix.rows
    if dim == 3 and sy.simplify(matrix + sy.eye(3)) == sy.zeros(3):
        return "-1"
    det_int = _expr_int(sy.simplify(matrix.det()))
    if det_int == -1:
        trace_int = _expr_int(sy.simplify(matrix.trace()))
        if order == 2 and trace_int == dim - 2:
            return f"m{class_index}"
        return f"-C{class_index}"
    return f"C{class_index}"


def _koster_gamma_labels(
    irreps: dict[str, Any],
    class_labels: Sequence[str],
    *,
    start_index: int,
    split_parity: bool,
) -> dict[str, str]:
    assigned: dict[str, str] = {}
    next_index = start_index
    if split_parity and "-1" in class_labels:
        inv_index = class_labels.index("-1")
        proper = [
            index for index, label in enumerate(class_labels) if _is_proper_class(label)
        ]
        grouped: dict[tuple[Any, ...], list[tuple[str, np.ndarray, str]]] = {}
        for name, row in irreps.items():
            chi = _row_chi(row)
            fingerprint = tuple(
                (round(float(chi[index].real), 8), round(float(chi[index].imag), 8))
                for index in proper
            )
            parity = "+" if chi[inv_index].real > 0 else "-"
            grouped.setdefault(fingerprint, []).append((name, chi, parity))
        ordered = sorted(
            grouped,
            key=lambda fingerprint: _chi_sort_key(
                np.asarray([complex(real, imag) for real, imag in fingerprint])
            ),
        )
        for fingerprint in ordered:
            members = grouped[fingerprint]
            plus = sorted(
                [item for item in members if item[2] == "+"],
                key=lambda item: _row_name_index(item[0]),
            )
            minus = sorted(
                [item for item in members if item[2] == "-"],
                key=lambda item: _row_name_index(item[0]),
            )
            for slot in range(max(len(plus), len(minus))):
                index = next_index
                next_index += 1
                if slot < len(plus):
                    assigned[plus[slot][0]] = _format_gamma(index, "+")
                if slot < len(minus):
                    assigned[minus[slot][0]] = _format_gamma(index, "-")
        return assigned

    items = [(name, _row_chi(row)) for name, row in irreps.items()]
    items.sort(key=lambda item: _chi_sort_key(item[1]) + (_row_name_index(item[0]),))
    for name, _chi in items:
        assigned[name] = _format_gamma(next_index)
        next_index += 1
    return assigned


def _koster_dpg_labels(
    ordinary_irreps: dict[str, Any], spinor_table: dict[str, Any]
) -> dict[str, str]:
    """Koster Γ names from qten class χ.

    Ordinary Γ indices continue. Centrosymmetric groups split each spinor type
    as Γn^+ / Γn^- by χ(i). χ numbers themselves are not rewritten.
    """
    class_labels = list(spinor_table["class_labels"])
    max_index, has_parity = _ordinary_gamma_extent(ordinary_irreps)
    return _koster_gamma_labels(
        spinor_table["irreps"],
        class_labels,
        start_index=max_index + 1,
        split_parity="-1" in class_labels and has_parity,
    )


def compute_spinor_irreps(group: FinitePointGroup) -> dict[str, Any]:
    r"""Build a class-wise spinor table from the group's own \(SU(2)\) section.

    Linear characters of the hat group with \(\chi(-1)=-\dim\) are kept as
    projective irreps of \(G\). Each packaged class entry is the average of
    those values, or \(0\) if the class is not \(\omega\)-regular.
    `characters_by_element` stores the hat-table section used by projectors.
    """
    elements = group.elements()
    if not elements:
        raise ValueError("Cannot compute spinor irreps of an empty group.")

    mult = _group_multiplication_table(group)
    omega, _lifts = factor_system_and_lifts(group)
    hat_characters, hat_classes = character_table(
        _extension_multiplication(mult, omega)
    )
    identity = _identity_index(mult)
    minus_identity = identity + len(elements)
    class_of_minus = next(
        index for index, members in enumerate(hat_classes) if minus_identity in members
    )

    projective: list[np.ndarray] = []
    for row in hat_characters:
        dim = complex(row[0]).real
        if abs(complex(row[class_of_minus]).real + dim) > 0.5:
            continue
        projective.append(row)

    if not projective:
        raise ValueError(
            f"No projective irreps found for {group.symbol or '<anonymous>'}."
        )

    hat_class_of = {}
    for hat_class_index, members in enumerate(hat_classes):
        for member in members:
            hat_class_of[member] = hat_class_index

    element_rows = [
        np.asarray(
            [row[hat_class_of[index]] for index in range(len(elements))],
            dtype=complex,
        )
        for row in projective
    ]
    chi_by_element = np.vstack(
        [element_rows[i] for i in _canonical_row_order(element_rows, identity)]
    )

    ordinary = group.ordinary_table()
    labels = list(ordinary["class_labels"])
    label_by_element = group._class_label_index_by_element()
    n_class = len(labels)

    irreps: dict[str, Any] = {}
    for irrep_index, row in enumerate(chi_by_element, start=1):
        totals = np.zeros(n_class, dtype=complex)
        counts = np.zeros(n_class, dtype=int)
        for element_index, character in enumerate(row):
            label_index = label_by_element[element_index]
            totals[label_index] += character
            counts[label_index] += 1
        class_characters = []
        for index in range(n_class):
            if counts[index] == 0:
                class_characters.append(0.0)
                continue
            values = [
                row[element_index]
                for element_index, label_index in enumerate(label_by_element)
                if label_index == index
            ]
            mean = totals[index] / counts[index]
            if any(abs(complex(value) - complex(mean)) > 1e-5 for value in values):
                # Not ω-regular: a projective character vanishes on the class.
                class_characters.append(0.0)
            else:
                class_characters.append(mean)
        if "1" in labels:
            dim = int(round(complex(class_characters[labels.index("1")]).real))
        else:
            dim = int(round(abs(complex(class_characters[0]).real)))
        irreps[f"spinor_{irrep_index}"] = {
            "dim": dim,
            "characters": [
                _encode_class_character(value) for value in class_characters
            ],
            # Class averages vanish on non-ω-regular classes. Projectors need
            # the hat-table section on each generated element.
            "characters_by_element": [
                _encode_class_character(complex(value)) for value in row
            ],
        }

    multiplicities = list(ordinary["multiplicities"])
    table = {
        "class_labels": labels,
        "multiplicities": multiplicities,
        "irreps": irreps,
        "source": "qten-su2-principal-v1",
    }
    for name, label in _koster_dpg_labels(ordinary["irreps"], table).items():
        irreps[name]["bilbao_label"] = label
    return table


def compute_ordinary_irreps(group: FinitePointGroup) -> dict[str, Any]:
    r"""Build a class-wise ordinary table from the generated group.

    Linear characters of \(G\) from the class algebra; they satisfy
    \(\sum_\mu d_\mu^2=|G|\) and are class functions, so no element-wise
    section is stored.
    """
    elements = group.elements()
    if not elements:
        raise ValueError("Cannot compute irreps of an empty group.")

    mult = _group_multiplication_table(group)
    characters, classes = character_table(mult)
    generated = [frozenset(members) for members in group.conjugacy_classes()]
    computed = [frozenset(members) for members in classes]
    try:
        perm = [computed.index(members) for members in generated]
    except ValueError as exc:
        raise ValueError(
            "Computed conjugacy classes do not match the generated group."
        ) from exc
    characters = characters[:, perm]

    conjugacy = group.conjugacy_classes()
    labels = [
        _live_class_label(
            matrix=sy.ImmutableDenseMatrix(
                sy.simplify(
                    elements[members[0]].rotation3
                    if elements[members[0]].rotation3 is not None
                    else elements[members[0]].irrep
                )
            ),
            order=elements[members[0]].group_order(),
            class_index=class_index,
            is_identity=0 in members,
        )
        for class_index, members in enumerate(conjugacy)
    ]
    identity = next(index for index, members in enumerate(generated) if 0 in members)
    multiplicities = [len(members) for members in generated]

    rows = list(characters)
    irreps: dict[str, Any] = {}
    ordered = (rows[i] for i in _canonical_row_order(rows, identity))
    for irrep_index, row in enumerate(ordered, start=1):
        dim = int(round(abs(complex(row[identity]).real)))
        irreps[f"irrep_{irrep_index}"] = {
            "dim": dim,
            "characters": [_encode_class_character(complex(value)) for value in row],
        }

    for name, label in _koster_gamma_labels(
        irreps,
        labels,
        start_index=1,
        split_parity="-1" in labels,
    ).items():
        irreps[name]["bilbao_label"] = label

    return {
        "class_labels": labels,
        "multiplicities": multiplicities,
        "irreps": irreps,
        "source": "qten-computed",
    }
