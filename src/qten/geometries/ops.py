"""
Geometry helper operations for lattice regions and momentum paths.

This module contains functional helpers built on top of
[`AffineSpace`][qten.geometries.spatials.AffineSpace],
[`Lattice`][qten.geometries.spatials.Lattice],
[`Offset`][qten.geometries.spatials.Offset], and
[`ReciprocalLattice`][qten.geometries.spatials.ReciprocalLattice]. The helpers
construct common real-space regions, nearest-neighbor site selections, strip
geometries, reciprocal-space paths, and related geometry data without adding
stateful wrapper classes.

Repository usage
----------------
Use this module when an operation derives a new region or path from existing
geometry objects rather than defining a new geometry type. Class definitions
and the core spatial algebra live in [`qten.geometries.spatials`][qten.geometries.spatials].
"""

from __future__ import annotations

import math
from itertools import combinations, product
from typing import Literal, cast

import numpy as np
import sympy as sy
from sympy import ImmutableDenseMatrix

from ._lattice_reduce import (
    closest_lattice_shifts,
    enumerate_lattice_points_within_radius,
    lll_reduce,
)
from .spatials import AffineSpace, Lattice, Offset, OffsetType, ReciprocalLattice


def _cutoff_from_sites(
    sites_with_distances: list[tuple[float, Offset[Lattice]]], n_nearest: int
) -> float | None:
    shell_count = 0
    previous_distance: float | None = None
    for distance, _ in sites_with_distances:
        if previous_distance is None or not math.isclose(
            distance, previous_distance, rel_tol=1e-9, abs_tol=1e-9
        ):
            shell_count += 1
            previous_distance = distance
            if shell_count == n_nearest:
                return distance
    return None


def _primitive_integer_direction(
    direction: Offset[Lattice],
) -> tuple[Lattice, int, int]:
    lattice = direction.space
    if lattice.dim != 2:
        raise ValueError(
            f"get_strip_region_2d currently supports only 2D lattices, got dim={lattice.dim}."
        )

    if direction.rep != ImmutableDenseMatrix([sy.nsimplify(x) for x in direction.rep]):
        raise ValueError("direction must have exact symbolic coordinates.")

    coords = [sy.nsimplify(x) for x in direction.rep]
    if any(coord.is_integer is not True for coord in coords):
        raise ValueError(
            "direction must be an integer lattice translation with no unit-cell fractional offset."
        )

    dx, dy = (int(coords[0]), int(coords[1]))
    if dx == 0 and dy == 0:
        raise ValueError("direction must be non-zero.")

    g = math.gcd(abs(dx), abs(dy))
    return lattice, dx // g, dy // g


def _strip_direction_data(
    direction: Offset[Lattice],
) -> tuple[Lattice, float, float, int, int]:
    lattice = direction.space
    if lattice.dim != 2:
        raise ValueError(
            f"get_strip_region_2d currently supports only 2D lattices, got dim={lattice.dim}."
        )

    coords = [sy.nsimplify(x) for x in direction.rep]
    if any(not coord.is_real for coord in coords):
        raise ValueError("direction must have real coordinates.")
    if coords[0] == 0 and coords[1] == 0:
        raise ValueError("direction must be non-zero.")

    if all(coord.is_integer is True for coord in coords):
        _, px, py = _primitive_integer_direction(direction)
        return lattice, float(px), float(py), px, py

    if any(not coord.is_rational for coord in coords):
        raise ValueError("direction must have exact integer or rational coordinates.")

    den_lcm = 1
    for coord in coords:
        den_lcm = math.lcm(den_lcm, int(cast(sy.Rational, coord).q))

    integer_coords = [int(cast(sy.Rational, coord) * den_lcm) for coord in coords]
    g = math.gcd(abs(integer_coords[0]), abs(integer_coords[1]))
    px = integer_coords[0] // g
    py = integer_coords[1] // g
    return lattice, float(coords[0]), float(coords[1]), px, py


def nearest_sites(
    lattice: Lattice, center: Offset[AffineSpace] | Offset[Lattice], n_nearest: int
) -> tuple[Offset[Lattice], ...]:
    """
    Return lattice sites through the `n_nearest`-th distinct distance shell.

    Sites are ordered by increasing distance from `center`, with lattice-site
    ordering used to break ties deterministically. `n_nearest=1` returns the
    nearest-distance shell, `n_nearest=2` returns the first two distinct
    distance shells, and so on. The center itself is included only when it
    coincides with a lattice site.

    Parameters
    ----------
    lattice : Lattice
        Finite lattice whose sites define the candidate region.
    center : Offset[AffineSpace] | Offset[Lattice]
        Center used to rank lattice sites by distance. The center may be an
        arbitrary offset in the lattice affine space and does not need to lie
        on a lattice site.
    n_nearest : int
        Number of distinct distance shells to include. `0` returns an empty
        region. If `n_nearest` exceeds the number of distinct distance shells
        in the finite lattice, all sites are returned.

    Returns
    -------
    tuple[Offset[Lattice], ...]
        Tuple of lattice sites whose distances from `center` lie in the first
        n_nearest distinct distance shells, ordered by increasing distance
        and then by the lattice-site ordering.

    Raises
    ------
    ValueError
        If `n_nearest` is negative or if `center.dim` does not match
        lattice.dim.
    """
    if isinstance(n_nearest, bool) or not isinstance(n_nearest, (int, np.integer)):
        raise TypeError(f"n_nearest must be an integer, got {n_nearest!r}.")
    n_nearest = int(n_nearest)
    if n_nearest < 0:
        raise ValueError(f"n_nearest must be non-negative, got {n_nearest}.")
    if center.dim != lattice.dim:
        raise ValueError(
            f"center must have dimension {lattice.dim} to match the lattice, got {center.dim}."
        )
    if n_nearest == 0:
        return ()

    sorted_unit_cell = sorted(lattice.unit_cell.items(), key=lambda item: str(item[0]))
    unit_cell_sites = tuple(site for _, site in sorted_unit_cell)
    total_sites = lattice.size * len(unit_cell_sites)
    center_rep = center.rebase(lattice).rep
    center_frac = np.array(center_rep.evalf(), dtype=np.float64).reshape(-1)
    basis_np = np.array(lattice.basis.evalf(), dtype=np.float64)
    l_red, u_mat = lll_reduce(basis_np)
    site_fracs = [
        np.array(site.rep.evalf(), dtype=np.float64).reshape(-1)
        for site in unit_cell_sites
    ]
    site_origins_lll = [
        tuple(
            int(v)
            for v in np.rint(
                np.linalg.solve(l_red, basis_np @ (center_frac - s_frac))
            ).astype(np.int64)
        )
        for s_frac in site_fracs
    ]

    discovered: dict[Offset[Lattice], float] = {}
    periods = lattice.diagonal_periods or lattice.invariant_factors
    max_local_radius = max(period // 2 for period in periods)
    cutoff_distance: float | None = None

    for radius in range(max_local_radius + 1):
        for site, origin_lll in zip(unit_cell_sites, site_origins_lll):
            ranges = [range(c - radius, c + radius + 1) for c in origin_lll]
            for z_tuple in product(*ranges):
                if radius and all(
                    abs(z_tuple[i] - origin_lll[i]) < radius for i in range(lattice.dim)
                ):
                    continue
                cell_offset = u_mat @ np.asarray(z_tuple, dtype=np.int64)
                cell_rep = ImmutableDenseMatrix(tuple(int(v) for v in cell_offset))
                candidate = Offset(
                    rep=ImmutableDenseMatrix(cell_rep + site.rep), space=lattice
                )
                if candidate in discovered:
                    continue
                discovered[candidate] = center.distance(candidate)

        if len(discovered) == total_sites:
            break

        if len(discovered) < n_nearest:
            continue

        local_sites = sorted(
            ((distance, site) for site, distance in discovered.items()),
            key=lambda item: (item[0], item[1]),
        )
        cutoff_distance = _cutoff_from_sites(local_sites, n_nearest)
        if cutoff_distance is not None:
            break

    if len(discovered) < total_sites and cutoff_distance is not None:
        # Exact Fincke--Pohst sphere enumeration in the LLL-reduced basis
        # guarantees no closer periodic neighbor is missed on sheared lattices.
        search_radius = cutoff_distance + 1e-7
        for site, s_frac in zip(unit_cell_sites, site_fracs):
            target_cart = basis_np @ (s_frac - center_frac)
            hits = enumerate_lattice_points_within_radius(
                basis_np, target_cart, search_radius
            )
            for m_row in hits:
                cell_rep = ImmutableDenseMatrix(tuple(int(v) for v in m_row))
                candidate = Offset(
                    rep=ImmutableDenseMatrix(cell_rep + site.rep), space=lattice
                )
                if candidate not in discovered:
                    discovered[candidate] = center.distance(candidate)
        sites_with_distances = sorted(
            ((distance, site) for site, distance in discovered.items()),
            key=lambda item: (item[0], item[1]),
        )
    elif len(discovered) == total_sites:
        sites_with_distances = sorted(
            ((distance, site) for site, distance in discovered.items()),
            key=lambda item: (item[0], item[1]),
        )
    else:
        sites_with_distances = sorted(
            (
                (center.distance(candidate), candidate)
                for cell in lattice.boundaries.representatives()
                for site in unit_cell_sites
                for candidate in (
                    Offset(rep=ImmutableDenseMatrix(cell + site.rep), space=lattice),
                )
            ),
            key=lambda item: (item[0], item[1]),
        )

    cutoff_distance = _cutoff_from_sites(sites_with_distances, n_nearest)

    if cutoff_distance is None:
        return tuple(site for _, site in sites_with_distances)

    return tuple(
        site
        for distance, site in sites_with_distances
        if distance < cutoff_distance
        or math.isclose(distance, cutoff_distance, rel_tol=1e-9, abs_tol=1e-9)
    )


def get_strip_region_2d(
    direction: Offset[Lattice],
    *,
    length_step: int,
    width_step: int,
    trim_step: int = 0,
    side: Literal["lhs", "rhs"] = "rhs",
    origin: Offset[AffineSpace] | Offset[Lattice] | None = None,
) -> tuple[Offset[Lattice], ...]:
    r"""
    Return a 2D rectangular strip region in strip coordinates induced by `direction`.

    This helper is defined only for 2D lattices.

    Let `r0` be the supplied [`origin`][qten.geometries.spatials.AffineSpace.origin] (or the lattice origin when omitted).
    Let \((d_x, d_y)\) be the supplied direction coordinates and let
    \(n = (-d_y, d_x)\) be the rotated transverse direction. `side="lhs"`
    grows toward positive \(n\) and `side="rhs"` grows toward negative \(n\).

    A lattice site belongs to the strip when some periodic image of that site
    satisfies both of the following:

    - Longitudinal bound:
      \(\mathrm{trim\_step}(d_x^2 + d_y^2)
      \le d_x(r_x-r_{0x}) + d_y(r_y-r_{0y})
      \le (\mathrm{length\_step}-1)(d_x^2+d_y^2)\).
    - Transverse bound:
      \(0 \le s[-d_y(r_x-r_{0x}) + d_x(r_y-r_{0y})]
      \le (\mathrm{width\_step}-1)(d_x^2+d_y^2)\).

    where \(s = 1\) for `"lhs"` and \(s = -1\) for `"rhs"`.

    `width_step` counts the transverse shell thickness including the main axis
    row in the rotated, scaled direction induced by `direction`. `trim_step`
    is a tail trimmer only: it advances the strip start along the
    longitudinal axis without affecting the transverse width.

    Parameters
    ----------
    direction : Offset[Lattice]
        Non-zero lattice translation on a 2D lattice whose direction defines
        both the strip axis and the scaled transverse direction.
    length_step : int
        Number of strip shells from the origin along the primitive direction.
    width_step : int
        Number of transverse shell rows including the main axis row.
    trim_step : int
        Number of longitudinal shells trimmed from the tail near the origin.
    side : Literal["lhs", "rhs"]
        Side on which transverse width shells are accumulated relative to the
        strip direction. `"lhs"` uses the positive rotated direction and
        `"rhs"` uses the negative one.
    origin : Offset[AffineSpace] | Offset[Lattice] | None
        Anchor point for the strip coordinates. If omitted, the zero offset in
        the lattice space is used. When provided, it is rebased into the
        lattice before evaluating strip membership.

    Returns
    -------
    tuple[Offset[Lattice], ...]
        Deduplicated lattice sites in the strip, ordered by the lattice-site
        ordering.

    Raises
    ------
    ValueError
        If the direction is invalid, the lattice is not 2D, or any step count
        is out of range.
    """
    if length_step < 0:
        raise ValueError(f"length_step must be non-negative, got {length_step}.")
    if width_step < 0:
        raise ValueError(f"width_step must be non-negative, got {width_step}.")
    if trim_step < 0:
        raise ValueError(f"trim_step must be non-negative, got {trim_step}.")
    if trim_step > length_step:
        raise ValueError(
            f"trim_step must not exceed length_step, got {trim_step} and {length_step}."
        )
    if side not in ("lhs", "rhs"):
        raise ValueError(f"side must be 'lhs' or 'rhs', got {side!r}.")
    if length_step == 0 or width_step == 0:
        return ()

    lattice, dx, dy, _px, _py = _strip_direction_data(direction)
    if origin is None:
        origin = lattice.origin()
    if origin.dim != lattice.dim:
        raise ValueError(
            f"origin must have dimension {lattice.dim} to match the lattice, got {origin.dim}."
        )
    origin_rep = np.array(origin.rebase(lattice).rep, dtype=float).reshape(-1)
    all_sites = lattice.cartes()
    if len(all_sites) == 0:
        return ()

    normal_x = -dy
    normal_y = dx
    normal_sign = 1 if side == "lhs" else -1
    direction_norm_sq = dx * dx + dy * dy
    longitudinal_min = trim_step * direction_norm_sq
    longitudinal_max = (length_step - 1) * direction_norm_sq
    transverse_min = 0
    transverse_max = (width_step - 1) * direction_norm_sq

    boundary_basis = np.array(lattice.boundaries.basis.tolist(), dtype=int)
    image_shifts = [
        boundary_basis @ np.array(shift, dtype=int)
        for shift in product((-1, 0, 1), repeat=lattice.dim)
    ]

    region: list[Offset[Lattice]] = []
    for site in all_sites:
        base_rep = np.array(site.rep, dtype=float).reshape(-1)
        include = False
        for shift in image_shifts:
            image_rep = base_rep + shift
            relative_rep = image_rep - origin_rep
            along = dx * relative_rep[0] + dy * relative_rep[1]
            across = normal_sign * (
                normal_x * relative_rep[0] + normal_y * relative_rep[1]
            )
            if (
                along >= longitudinal_min - 1e-9
                and along <= longitudinal_max + 1e-9
                and across >= transverse_min - 1e-9
                and across <= transverse_max + 1e-9
            ):
                include = True
                break
        if include:
            region.append(site)

    return tuple(sorted(region))


def _snap_unit_torus(coords: np.ndarray) -> np.ndarray:
    """Wrap fractional coordinates into ``[0, 1)``, snapping near-0/near-1 values to ``0.0``."""
    out = np.mod(coords, 1.0)
    near_zero = np.isclose(out, 0.0, atol=1e-12, rtol=0.0) | np.isclose(
        out, 1.0, atol=1e-12, rtol=0.0
    )
    return np.where(near_zero, 0.0, out)


def _frechet_1d_axis_candidates(
    vals: np.ndarray, *, max_extra: int = 0
) -> tuple[list[float], list[float]]:
    """Return ``(global_minimizers, seed_candidates)`` of the 1D periodic least-squares center."""
    n = int(vals.shape[0])
    s = np.sort(vals)
    sum_u = float(np.sum(s))
    sum_sq = float(np.sum(s * s))
    prefix = np.concatenate(([0.0], np.cumsum(s[:-1])))
    j_arr = np.arange(n, dtype=np.float64)
    means = (sum_u + j_arr) / float(n)
    variances = sum_sq + 2.0 * prefix + j_arr - float(n) * means * means
    min_var = float(np.min(variances))
    tol = 1e-11 * max(1.0, abs(min_var))

    order = np.argsort(variances, kind="mergesort")
    global_mins: list[float] = []
    seeds: list[float] = []
    for idx in order:
        c = float(_snap_unit_torus(np.array([means[idx]], dtype=np.float64))[0])
        if variances[idx] <= min_var + tol:
            if not any(abs(c - g) <= 1e-10 for g in global_mins):
                global_mins.append(c)
        if not any(abs(c - g) <= 1e-10 for g in seeds):
            seeds.append(c)
            if (
                len(seeds) >= max(len(global_mins), max_extra)
                and variances[idx] > min_var + tol
            ):
                break
    global_mins.sort()
    return global_mins, seeds


def _periodic_frechet_center(
    wrapped_frac: np.ndarray, period_basis: np.ndarray
) -> np.ndarray:
    r"""Return a permutation-invariant periodic least-squares (Fréchet) center.

    Minimizes :math:`F(c) = \sum_i d_{\mathrm{PBC}}(c, x_i)^2` in the metric
    defined by ``period_basis``. Guaranteed globally optimal for 1D periodic
    spaces (arbitrary ``n``) and multi-dimensional spaces with ``n**d <= 512``
    via exhaustive critical-point enumeration; for larger high-dimensional sets
    (``n**d > 512``), uses deterministic permutation-invariant multi-start
    CVP-unwrapping local refinement (approximate periodic Fréchet center).
    Tied minimizers are broken deterministically by lexicographic order in
    ``[0, 1)^d``.
    """
    u_raw = _snap_unit_torus(np.asarray(wrapped_frac, dtype=np.float64))
    n, d = int(u_raw.shape[0]), int(u_raw.shape[1])
    if n == 1:
        return u_raw[0]
    # Canonicalize point order so floating-point evaluation is bit-for-bit permutation invariant.
    u = u_raw[np.lexsort(u_raw.T[::-1])]

    if d == 1:
        global_mins, _ = _frechet_1d_axis_candidates(u[:, 0])
        return np.array([global_mins[0]], dtype=np.float64)

    basis = np.asarray(period_basis, dtype=np.float64)

    def _pbc_obj(center: np.ndarray) -> float:
        diffs_frac = (u - center).T  # (d, n)
        shifts = closest_lattice_shifts(basis, basis @ diffs_frac)
        disp_cart = basis @ (diffs_frac + shifts.astype(np.float64))
        return float(np.sum(disp_cart * disp_cart))

    def _refine_cvp(seed: np.ndarray) -> np.ndarray:
        c = _snap_unit_torus(seed)
        for _ in range(12):
            diffs_frac = (u - c).T
            shifts = closest_lattice_shifts(basis, basis @ diffs_frac)
            unwrapped = u + shifts.T.astype(np.float64)
            c_next = _snap_unit_torus(np.mean(unwrapped, axis=0))
            if float(np.max(np.abs(c_next - c))) <= 1e-13:
                return c_next
            c = c_next
        return c

    seed_list: list[np.ndarray] = []
    if n**d <= 512:
        # Every interior stationary point lies on mean(u) + {0..n-1}^d / n (mod 1).
        mean0 = np.mean(u, axis=0)
        for shifts_m in product(range(n), repeat=d):
            cand = _snap_unit_torus(
                mean0 + np.asarray(shifts_m, dtype=np.float64) / float(n)
            )
            seed_list.append(cand)
    else:
        axis_seeds: list[list[float]] = []
        for ax in range(d):
            gmins, extra = _frechet_1d_axis_candidates(u[:, ax], max_extra=2)
            axis_seeds.append(extra[: max(len(gmins), 2)])
        for tup in product(*axis_seeds):
            seed_list.append(_refine_cvp(np.asarray(tup, dtype=np.float64)))

    # Deduplicate candidate set before exact PBC objective scoring.
    unique_cands: list[np.ndarray] = []
    for cand in seed_list:
        c_snap = _snap_unit_torus(cand)
        if not any(
            float(np.max(np.abs(c_snap - prev))) <= 1e-10 for prev in unique_cands
        ):
            unique_cands.append(c_snap)

    scored = [(_pbc_obj(c), c) for c in unique_cands]
    min_obj = min(obj for obj, _ in scored)
    tol = 1e-11 * max(1.0, min_obj)
    tied = [c for obj, c in scored if obj <= min_obj + tol]
    tied.sort(key=lambda vec: tuple(float(x) for x in vec))
    return tied[0]


def center_of_region(region: tuple[OffsetType, ...]) -> OffsetType:
    """
    Return the arithmetic center of a non-empty region of offsets or momenta.

    On periodic spaces (``Lattice`` and ``ReciprocalLattice``), computes a
    permutation-invariant periodic Fréchet least-squares center minimizing
    :math:`\\sum_i d_{\\mathrm{PBC}}(c, x_i)^2` (exact global optimum for 1D
    and multi-dimensional sets with ``len(region) ** dim <= 512``, and
    deterministic multi-start CVP local refinement for larger high-dimensional
    sets, with lexicographic tie-breaking in ``[0, 1)^d``). Single-point and
    identical-point regions preserve their exact symbolic coordinates.

    Parameters
    ----------
    region : tuple[Offset, ...] | tuple[Momentum, ...]
        Non-empty tuple of spatial points. All entries must share the same
        concrete type and affine space.

    Returns
    -------
    Offset | Momentum
        Arithmetic mean of the region coordinates, returned as the same type as
        the input entries.

    Raises
    ------
    ValueError
        If `region` is empty.
    TypeError
        If region entries do not all share the same concrete type and space.
    """
    if len(region) == 0:
        raise ValueError("region must be non-empty.")

    first = region[0]
    point_type = type(first)

    for point in region[1:]:
        if type(point) is not point_type:
            raise TypeError("region entries must all have the same concrete type.")
        if point.space != first.space:
            raise TypeError("region entries must all belong to the same space.")

    if isinstance(first.space, Lattice):
        if all(point == first for point in region[1:]):
            return first
        boundary_sym = first.space.boundaries.basis
        boundary_inv_sym = boundary_sym.inv()
        boundary_basis = np.array(boundary_sym.evalf(), dtype=np.float64)
        supercell_basis = (
            np.array(first.space.basis.evalf(), dtype=np.float64) @ boundary_basis
        )
        wrapped = np.stack(
            [
                np.array(
                    (boundary_inv_sym @ point.rep).evalf(),
                    dtype=np.float64,
                ).reshape(-1)
                for point in region
            ]
        )
        mean_boundary = _periodic_frechet_center(wrapped, supercell_basis)
        shifts = closest_lattice_shifts(
            supercell_basis,
            supercell_basis @ (_snap_unit_torus(wrapped) - mean_boundary).T,
        )
        total_rep = sy.zeros(first.dim, 1)
        for i, point in enumerate(region):
            shift_vec = ImmutableDenseMatrix([int(v) for v in shifts[:, i]])
            total_rep += point.rep + boundary_sym @ shift_vec
        mean_rep = ImmutableDenseMatrix(sy.simplify(total_rep / len(region)))
        exact_center = point_type(rep=mean_rep, space=first.space)
        exact_bdry = _snap_unit_torus(
            np.array(
                (boundary_inv_sym @ exact_center.rep).evalf(), dtype=np.float64
            ).reshape(-1)
        )
        torus_diff = np.abs(exact_bdry - mean_boundary)
        if float(np.max(np.minimum(torus_diff, 1.0 - torus_diff))) <= 1e-6:
            return exact_center
        mean_rep_np = boundary_basis @ mean_boundary
        mean_rep_fb = ImmutableDenseMatrix(
            [
                sy.nsimplify(float(x), rational=True, tolerance=1e-10)
                for x in mean_rep_np
            ]
        )
        return point_type(rep=mean_rep_fb, space=first.space)

    if isinstance(first.space, ReciprocalLattice):
        if all(point == first for point in region[1:]):
            return cast(OffsetType, first.fractional())
        recip_basis = np.array(first.space.basis.evalf(), dtype=np.float64)
        wrapped = np.stack(
            [
                np.array(point.rep.evalf(), dtype=np.float64).reshape(-1)
                for point in region
            ]
        )
        mean_rep_np = _periodic_frechet_center(wrapped, recip_basis)
        shifts = closest_lattice_shifts(
            recip_basis,
            recip_basis @ (_snap_unit_torus(wrapped) - mean_rep_np).T,
        )
        total_rep = sy.zeros(first.dim, 1)
        for i, point in enumerate(region):
            shift_vec = ImmutableDenseMatrix([int(v) for v in shifts[:, i]])
            total_rep += point.fractional().rep + shift_vec
        mean_rep = ImmutableDenseMatrix(sy.simplify(total_rep / len(region)))
        exact_center = cast(
            OffsetType, point_type(rep=mean_rep, space=first.space).fractional()
        )
        exact_frac = _snap_unit_torus(
            np.array(exact_center.rep.evalf(), dtype=np.float64).reshape(-1)
        )
        torus_diff = np.abs(exact_frac - mean_rep_np)
        if float(np.max(np.minimum(torus_diff, 1.0 - torus_diff))) <= 1e-6:
            return exact_center
        mean_rep_fb = ImmutableDenseMatrix(
            [
                sy.nsimplify(float(x), rational=True, tolerance=1e-10)
                for x in mean_rep_np
            ]
        )
        return point_type(rep=mean_rep_fb, space=first.space)

    total = first.rep
    for point in region[1:]:
        total += point.rep

    return point_type(rep=ImmutableDenseMatrix(total / len(region)), space=first.space)


def region_centering(
    region: tuple[OffsetType, ...], center: OffsetType
) -> tuple[OffsetType, ...]:
    """
    Translate a region so that its arithmetic center lands at `center`.

    Parameters
    ----------
    region : tuple[Offset, ...] | tuple[Momentum, ...]
        Region to translate. All entries must share the same concrete type and
        affine space.
    center : Offset | Momentum
        Target center for the translated region. It must have the same
        concrete type and affine space as the region entries.

    Returns
    -------
    tuple[Offset, ...] | tuple[Momentum, ...]
        Region translated by `center - center_of_region(region)`. Empty input
        returns an empty tuple.

    Raises
    ------
    TypeError
        If region entries do not all share the same concrete type and space,
        or if `center` does not match them.
    """
    if len(region) == 0:
        return ()

    first = region[0]
    point_type = type(first)

    for point in region[1:]:
        if type(point) is not point_type:
            raise TypeError("region entries must all have the same concrete type.")
        if point.space != first.space:
            raise TypeError("region entries must all belong to the same space.")

    if type(center) is not point_type:
        raise TypeError(
            "center must have the same concrete type as the region entries."
        )
    if center.space != first.space:
        raise TypeError("center must belong to the same space as the region entries.")

    translation = cast(OffsetType, center - center_of_region(region))
    return tuple(cast(OffsetType, point + translation) for point in region)


def region_tile(
    region: tuple[OffsetType, ...],
    bases: tuple[OffsetType, ...],
    counts: tuple[int, ...],
) -> tuple[OffsetType, ...]:
    r"""
    Tile a region by integer combinations of the supplied translation bases.

    The returned region contains translations of every point in `region` by
    offsets

    \(\sum_i n_i b_i\), with \(0 \le n_i < \mathrm{counts}[i]\),

    where `b_i` are the entries of `bases`.

    Parameters
    ----------
    region : tuple[Offset, ...] | tuple[Momentum, ...]
        Region to translate. All entries must share the same concrete type and
        affine space.
    bases : tuple[Offset, ...] | tuple[Momentum, ...]
        Translation basis vectors. All entries must share the same concrete
        type and affine space as the region entries.
    counts : tuple[int, ...]
        Number of repetitions along each translation basis. Each entry must be
        non-negative.

    Returns
    -------
    tuple[Offset, ...] | tuple[Momentum, ...]
        Deduplicated tiled region, ordered by the point ordering.

    Raises
    ------
    TypeError
        If region or basis entries do not all share the same concrete type and
        space.
    ValueError
        If `counts` has the wrong length or contains negative entries.
    """
    if len(region) == 0:
        return ()

    if len(bases) != len(counts):
        raise ValueError(
            f"bases and counts must have the same length, got {len(bases)} and {len(counts)}."
        )
    if any(count < 0 for count in counts):
        raise ValueError(f"counts must be non-negative, got {counts}.")
    if any(count == 0 for count in counts):
        return ()

    first = region[0]
    point_type = type(first)

    for point in region[1:]:
        if type(point) is not point_type:
            raise TypeError("region entries must all have the same concrete type.")
        if point.space != first.space:
            raise TypeError("region entries must all belong to the same space.")

    for basis in bases:
        if type(basis) is not point_type:
            raise TypeError(
                "basis entries must all have the same concrete type as the region entries."
            )
        if basis.space != first.space:
            raise TypeError(
                "basis entries must all belong to the same space as the region entries."
            )

    tiled: dict[OffsetType, None] = {}
    for coefficients in product(*(range(count) for count in counts)):
        translation_rep = sum(
            (
                coefficient * basis.rep
                for coefficient, basis in zip(coefficients, bases)
            ),
            ImmutableDenseMatrix.zeros(first.dim, 1),
        )
        translation = point_type(
            rep=ImmutableDenseMatrix(translation_rep), space=first.space
        )
        for point in region:
            tiled[cast(OffsetType, point + translation)] = None

    return tuple(sorted(tiled))


def _circumcenter(points: np.ndarray) -> np.ndarray | None:
    base = points[0]
    linear = 2.0 * (points[1:] - base)
    rhs = np.sum(points[1:] ** 2, axis=1) - np.sum(base**2)

    if np.linalg.matrix_rank(linear) < points.shape[1]:
        return None

    return np.linalg.solve(linear, rhs)


def interstitial_centers(region: tuple[OffsetType, ...]) -> tuple[OffsetType, ...]:
    """
    Return centers of locally maximal empty spheres supported by `region`.

    Candidate gap points are built as circumcenters of local simplices formed
    from nearby sites. A candidate is retained when its defining sites are
    equidistant from the center and no input point lies strictly closer. This
    recovers square-lattice plaquette centers and also produces non-trivial
    interstitial centers for multi-sublattice 3D crystals.

    Parameters
    ----------
    region : tuple[Offset, ...] | tuple[Momentum, ...]
        Spatial points defining the candidate corner set. All entries must
        share the same concrete type and affine space.

    Returns
    -------
    tuple[Offset, ...] | tuple[Momentum, ...]
        Interstitial centers, returned as the same concrete type as the inputs
        and ordered lexicographically by point coordinates.

    Raises
    ------
    TypeError
        If region entries do not all share the same concrete type and space.
    """
    if len(region) == 0:
        return ()

    first = region[0]
    point_type = type(first)

    for point in region[1:]:
        if type(point) is not point_type:
            raise TypeError("region entries must all have the same concrete type.")
        if point.space != first.space:
            raise TypeError("region entries must all belong to the same space.")

    if len(region) < first.dim + 1:
        return ()

    coords = np.stack([point.to_vec(np.ndarray) for point in region])
    pairwise_distances = np.linalg.norm(coords[:, np.newaxis, :] - coords, axis=2)
    np.fill_diagonal(pairwise_distances, np.inf)

    neighborhood_size = min(len(region), max(8, 4 * first.dim + 2))
    min_support = max(first.dim + 1, 4)
    tolerance = 1e-7
    centers_by_rep: dict[tuple, OffsetType] = {}

    for seed_idx in range(len(region)):
        nearest = np.argsort(pairwise_distances[seed_idx])[: neighborhood_size - 1]
        for neighbor_indices in combinations(nearest, first.dim):
            simplex_indices = (seed_idx, *neighbor_indices)
            center_cart = _circumcenter(coords[list(simplex_indices)])
            if center_cart is None:
                continue

            radius = np.linalg.norm(coords[seed_idx] - center_cart)
            distances = np.linalg.norm(coords - center_cart, axis=1)
            if np.any(distances < radius - tolerance):
                continue

            if (
                np.count_nonzero(
                    np.isclose(distances, radius, atol=tolerance, rtol=tolerance)
                )
                < min_support
            ):
                continue

            center_rep = first.space.basis.inv() @ ImmutableDenseMatrix(center_cart)
            center_rep = ImmutableDenseMatrix(
                [sy.nsimplify(coord) for coord in center_rep]
            )
            center = point_type(rep=center_rep, space=first.space)
            centers_by_rep[tuple(center.rep)] = center

    return tuple(sorted(centers_by_rep.values()))
