"""Real-space decay measures that do not depend on a lattice model.

The Wigner–Seitz inradius, the full span ``2 r_ws``, the minimum image, and
the exponential / power-law / hybrid tail fits are the same in one, two, and
three dimensions. Callers that want the hopping noise floor pass
``noise_floor=NOISE_FLOOR`` (``1e-10`` of the peak) into :func:`tail_partition`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._lattice_reduce import (
    closest_lattice_shifts as _closest_lattice_shifts,
    lll_reduce as _lll_reduce,
    shortest_nonzero_lattice_length as _shortest_nonzero_lattice_length,
)

NOISE_FLOOR = 1e-10


def sig(value: float, digits: int = 6) -> float:
    """Round a positive scale to ``digits`` significant figures."""
    if not np.isfinite(value):
        return float(value)
    return float(f"{float(value):.{digits}e}")


def ws_inradius(basis: np.ndarray, shape: tuple[int, ...]) -> float:
    """Radius of the sphere inscribed in the supercell Wigner--Seitz cell.

    Computes ``0.5 * lambda_1(L)`` where ``L = A diag(N)`` and ``lambda_1(L)``
    is the exact shortest nonzero supercell lattice vector length found via LLL
    basis reduction and sphere enumeration (basis-invariant under arbitrary
    unimodular shears).
    """
    metric = np.asarray(basis, dtype=np.float64)
    period = np.asarray(shape, dtype=np.float64)
    if metric.ndim != 2 or metric.shape[1] != len(shape):
        raise ValueError(
            f"basis must have shape (D, {len(shape)}), got {metric.shape}."
        )
    if not (np.isfinite(metric).all() and np.isfinite(period).all()):
        raise ValueError("basis and shape must be finite.")
    if np.any(period <= 0.0):
        raise ValueError(f"shape entries must be positive, got {shape!r}.")
    supercell = metric @ np.diag(period)
    return 0.5 * _shortest_nonzero_lattice_length(supercell)


def cell_edge(basis: np.ndarray, shape: tuple[int, ...]) -> float:
    """Shortest cartesian edge of the supercell that periods the mesh."""
    return 2.0 * ws_inradius(basis, shape)


def directional_period(
    basis: np.ndarray,
    shape: tuple[int, ...],
    direction: np.ndarray,
) -> float:
    """Full Wigner--Seitz span ``2 r_ws`` along one cartesian direction.

    ``r_ws`` is ``min_G |G|^2 / (2 |u · G|)`` over nonzero supercell vectors
    ``G``. When a lattice vector lies on the axis this span is that period.
    """
    raw_supercell = np.asarray(basis, dtype=float) @ np.diag(np.asarray(shape, dtype=float))
    supercell, _ = _lll_reduce(raw_supercell)
    dimension = int(supercell.shape[1])
    unit = np.asarray(direction, dtype=float)
    unit = unit / float(np.linalg.norm(unit))
    best = float("inf")
    for column in range(dimension):
        vector = supercell[:, column]
        dot = abs(float(unit @ vector))
        if dot > 1e-14:
            best = min(best, float(vector @ vector) / dot)
    if not np.isfinite(best):
        raise RuntimeError("No supercell vector projects onto the requested axis.")
    smallest = float(np.min(np.linalg.svd(supercell, compute_uv=False)))
    bound = int(np.ceil(best / smallest)) + 1
    for shift in itertools.product(range(-bound, bound + 1), repeat=dimension):
        if all(value == 0 for value in shift):
            continue
        vector = supercell @ np.asarray(shift, dtype=float)
        length = float(np.linalg.norm(vector))
        if length > best:
            continue
        dot = abs(float(unit @ vector))
        if dot <= 1e-14:
            continue
        best = min(best, float(vector @ vector) / dot)
    return best


def minimum_image_vectors(
    basis: np.ndarray,
    delta: np.ndarray,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Exact shortest supercell image of fractional displacements ``delta``.

    ``delta`` has shape ``(D, n)``. Finds the exact integer supercell shift
    ``m`` in ``Z^D`` minimizing ``||A (delta + N m)||_2`` via LLL reduction
    and Fincke--Pohst sphere enumeration (provably complete for arbitrary
    sheared cells and displacements). Equal distances keep the centered image.
    """
    metric = np.asarray(basis, dtype=np.float64)
    vectors = np.array(delta, dtype=np.float64, copy=True)
    if vectors.ndim != 2:
        raise ValueError(f"delta must have shape (D, n), got {vectors.shape}.")
    dimension, n_pts = int(vectors.shape[0]), int(vectors.shape[1])
    if len(shape) != dimension:
        raise ValueError(
            f"shape length ({len(shape)}) must match delta rows ({dimension})."
        )
    if n_pts == 0:
        return vectors
    periods = np.asarray(shape, dtype=np.float64)
    supercell = metric @ np.diag(periods)
    targets_cart = metric @ vectors
    shifts = _closest_lattice_shifts(supercell, targets_cart, prefer_zero_tie=True)
    return vectors + periods[:, None] * shifts.astype(np.float64)


def bin_max(radii: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max-pool ``values`` onto radii rounded to 4 decimals."""
    radii = np.asarray(radii, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float).reshape(-1)
    keep = (radii > 1e-6) & np.isfinite(values)
    if not np.any(keep):
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    keys = np.round(radii[keep], 4)
    kept = values[keep]
    order = np.argsort(keys, kind="mergesort")
    keys = keys[order]
    kept = kept[order]
    _unique, starts = np.unique(keys, return_index=True)
    return keys[starts].astype(float), np.maximum.reduceat(kept, starts)


def _fit_linear_if_identifiable(
    x: np.ndarray, y: np.ndarray
) -> tuple[float, float] | None:
    """Fit ``y ~ slope * x + intercept`` only when design matrix ``[x, 1]`` has full rank 2."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 2 or not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
        return None
    x_span = float(np.max(x_arr) - np.min(x_arr))
    x_scale = max(1.0, float(np.max(np.abs(x_arr))))
    if x_span <= 1e-12 * x_scale:
        return None
    design = np.column_stack([x_arr, np.ones_like(x_arr)])
    if int(np.linalg.matrix_rank(design)) < 2:
        return None
    coef, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        return None
    return slope, intercept


def _slope_pair(
    radii: np.ndarray, values: np.ndarray
) -> tuple[float | None, float | None, int]:
    """Local ``kappa = -d ln A / dr`` and ``alpha = -d ln A / d ln r``."""
    mask = (radii > 1e-8) & (values > 0.0) & np.isfinite(radii) & np.isfinite(values)
    count = int(np.count_nonzero(mask))
    if count < 2:
        return None, None, count
    fit_r = np.asarray(radii, dtype=np.float64)[mask]
    logs = np.log(np.asarray(values, dtype=np.float64)[mask])
    lin = _fit_linear_if_identifiable(fit_r, logs)
    if lin is None:
        return None, None, count
    slope, _ = lin
    alpha = None
    if np.all(fit_r > 0.0):
        pow_lin = _fit_linear_if_identifiable(np.log(fit_r), logs)
        if pow_lin is not None:
            alpha = sig(-pow_lin[0])
    return sig(-slope), alpha, count


def tail_partition(
    radii: np.ndarray,
    values: np.ndarray,
    cell_edge: float,
    *,
    noise_floor: float = 0.0,
) -> dict[str, Any]:
    """Slopes on ``r < 0.4 L`` and the periodic floor on ``[0.45 L, 0.50 L]``.

    The first half is ``r < 0.2 L`` and the second half is ``0.2 L <= r < 0.4 L``.
    ``kappa`` is the positive exponential decay rate and ``alpha`` is the
    positive power-law exponent. ``floor`` is the max amplitude in the window
    where the periodic image dominates. ``noise_floor`` drops shells at or
    below that fraction of the peak before the fit, so padded machine zeros
    do not enter the logarithm.
    """
    radii = np.asarray(radii, dtype=float).reshape(-1)
    values = np.array(values, dtype=float, copy=True).reshape(-1)
    if noise_floor > 0.0 and values.size:
        peak = float(np.max(values))
        if peak > 0.0:
            values[values <= peak * float(noise_floor)] = 0.0
    edge = float(cell_edge)
    positive = (radii > 1e-8) & (values > 0.0)
    first = positive & (radii < 0.2 * edge)
    second = positive & (radii >= 0.2 * edge) & (radii < 0.4 * edge)
    floor_mask = positive & (radii >= 0.45 * edge) & (radii <= 0.50 * edge + 1e-8)
    kappa_first, alpha_first, n_first = _slope_pair(radii[first], values[first])
    kappa_second, alpha_second, n_second = _slope_pair(radii[second], values[second])
    floor = sig(float(np.max(values[floor_mask]))) if np.any(floor_mask) else None
    shells = [
        {"r": round(float(radius), 4), "max_val": sig(float(value))}
        for radius, value in zip(radii, values, strict=True)
        if radius > 1e-6 and value > 0.0
    ]
    return {
        "L": round(edge, 6),
        "kappa_first": kappa_first,
        "alpha_first": alpha_first,
        "n_first": n_first,
        "kappa_second": kappa_second,
        "alpha_second": alpha_second,
        "n_second": n_second,
        "floor": floor,
        "shells": shells,
    }


def slope_row(
    quantity: str,
    name: str,
    direction: str,
    item: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "quantity": quantity,
        "name": name,
        "direction": direction,
        "kappa_first": item.get("kappa_first"),
        "alpha_first": item.get("alpha_first"),
        "kappa_second": item.get("kappa_second"),
        "alpha_second": item.get("alpha_second"),
        "n_first": item.get("n_first"),
        "n_second": item.get("n_second"),
        "floor": item.get("floor"),
        "L": item.get("L"),
    }


def radial_second_moment(displacements: np.ndarray, weights: np.ndarray) -> float:
    """Marzari--Vanderbilt spread ``<|r - <r>|^2>`` of one orbital.

    ``displacements`` has shape ``(D, n)`` and ``weights`` has shape ``(n,)``.
    Evaluated in centered form to avoid catastrophic cancellation for large
    coordinates.
    """
    disp = np.asarray(displacements, dtype=np.float64)
    load = np.asarray(weights, dtype=np.float64).reshape(-1)
    if disp.ndim != 2 or disp.shape[1] != load.shape[0]:
        raise ValueError(
            f"displacements must have shape (D, {load.shape[0]}), got {disp.shape}"
        )
    if not (np.isfinite(disp).all() and np.isfinite(load).all()):
        raise ValueError("displacements and weights must be finite.")
    norm = float(load.sum())
    if norm <= 0.0:
        return 0.0
    center = (disp * load).sum(axis=1) / norm
    shifted = disp - center[:, None]
    return float(np.sum(np.sum(shifted**2, axis=0) * load) / norm)


def window_overshoot(
    coarse_window: Sequence[float],
    fine_window: Sequence[float],
) -> float:
    """How far the upscaled window extends outside the coarse reference window.

    Both edges are added. This is the Gibbs overshoot that tracks the ``d > 4``
    hopping tail.
    """
    coarse_min, coarse_max = float(coarse_window[0]), float(coarse_window[1])
    fine_min, fine_max = float(fine_window[0]), float(fine_window[1])
    return round(
        max(0.0, fine_max - coarse_max) + max(0.0, coarse_min - fine_min),
        6,
    )


def _log_score(logs: np.ndarray, predicted: np.ndarray) -> float:
    residual = float(np.sum((logs - predicted) ** 2))
    variance = float(np.sum((logs - logs.mean()) ** 2))
    return 1.0 - residual / variance if variance > 0 else 0.0


def exponential_window(
    radii: np.ndarray,
    values: np.ndarray,
    *,
    half_cell: float,
    min_radius: float | None = None,
    max_radius: float | None = None,
    noise_floor: float = 1e-12,
) -> np.ndarray:
    """Mask samples in ``[r_min, r_max]`` inside the cell without amplitude clipping.

    ``r_min`` is ``nearest * 1.15`` (or ``max(nearest * 1.15, min_radius)``
    when ``min_radius`` is provided). ``r_max`` defaults to ``0.8 * half_cell``
    (``0.4 * L``) to avoid periodic wraparound, or ``min(0.8 * half_cell, max_radius)``.
    Samples at or below ``peak * noise_floor`` (default ``1e-12``) are dropped
    only as numerical zero.
    """
    radii = np.asarray(radii, dtype=float)
    values = np.asarray(values, dtype=float)
    usable = (radii > 1e-6) & (values > 0.0)
    window = np.zeros(radii.shape, dtype=bool)
    if not np.any(usable):
        return window
    peak = float(np.max(values[usable]))
    if peak <= 0.0:
        return window
    inside = usable & (values > peak * float(noise_floor)) & (radii < half_cell)
    if not np.any(inside):
        return window
    nearest = float(np.min(radii[inside]))
    lower = nearest * 1.15
    if min_radius is not None and float(min_radius) > lower:
        past_min = radii >= float(min_radius)
    else:
        past_min = radii > lower
    upper = 0.8 * float(half_cell)
    if max_radius is not None:
        upper = min(upper, float(max_radius))
    return inside & past_min & (radii <= upper)


def exponential_fit(
    radii: np.ndarray,
    values: np.ndarray,
    *,
    half_cell: float,
    min_radius: float | None = None,
    max_radius: float | None = None,
    noise_floor: float = 1e-12,
    visible_floor: float = 1e-12,
) -> dict[str, Any] | None:
    """Fit ``log(amplitude)`` against distance on an unbiased radial window.

    Radii at or below ``1e-6`` and non-positive amplitudes are dropped. Visible
    samples stay inside ``half_cell`` and above ``peak * visible_floor``
    (default ``1e-12``). The exponential, power-law, and hybrid
    ``A r^{-β} exp(-κ r)`` fits use :func:`exponential_window` on
    ``[r_min, r_max]`` above ``peak * noise_floor`` and are reported for four
    or more samples. ``alpha_eff`` is ``β + κ r`` on those radii.
    """
    radii = np.asarray(radii, dtype=float)
    values = np.asarray(values, dtype=float)
    usable = (radii > 1e-6) & (values > 0.0)
    if not np.any(usable):
        return None
    peak = float(np.max(values[usable]))
    if peak <= 0.0:
        return None
    visible_mask = usable & (values > peak * float(visible_floor)) & (radii < half_cell)
    if not np.any(visible_mask):
        return None
    order = np.argsort(radii[visible_mask], kind="mergesort")
    visible_radii = radii[visible_mask][order]
    visible_values = values[visible_mask][order]
    window = exponential_window(
        radii,
        values,
        half_cell=half_cell,
        min_radius=min_radius,
        max_radius=max_radius,
        noise_floor=noise_floor,
    )
    result: dict[str, Any] = {
        "distance": [float(radius) for radius in visible_radii],
        "amplitude": [float(value) for value in visible_values],
        "nearest_distance": float(visible_radii[0]),
        "half_cell": round(half_cell, 4),
    }
    if int(np.count_nonzero(window)) < 4:
        return result
    window_order = np.argsort(radii[window], kind="mergesort")
    fit_radii = radii[window][window_order]
    logs = np.log(values[window][window_order])

    exp_fit = _fit_linear_if_identifiable(fit_radii, logs)
    pow_fit = _fit_linear_if_identifiable(np.log(fit_radii), logs)
    if exp_fit is None or pow_fit is None:
        return result

    slope, intercept = exp_fit
    power_slope, power_intercept = pow_fit

    fit_payload: dict[str, Any] = {
        "xi": round(-1.0 / slope, 4) if slope < 0 else None,
        "exponential_r2": round(_log_score(logs, slope * fit_radii + intercept), 4),
        "power_alpha": round(-power_slope, 4),
        "power_r2": round(
            _log_score(logs, power_slope * np.log(fit_radii) + power_intercept), 4
        ),
        "fit_distance": fit_radii.tolist(),
        "fit_exponential": np.exp(slope * fit_radii + intercept).tolist(),
        "fit_power": np.exp(
            power_slope * np.log(fit_radii) + power_intercept
        ).tolist(),
        "fit_slope": slope,
        "fit_intercept": intercept,
    }

    hybrid_design = np.column_stack(
        [np.ones_like(fit_radii), np.log(fit_radii), fit_radii]
    )
    if int(np.linalg.matrix_rank(hybrid_design)) == 3:
        hybrid_coef, _, _, _ = np.linalg.lstsq(hybrid_design, logs, rcond=None)
        hybrid_beta = -float(hybrid_coef[1])
        hybrid_kappa = -float(hybrid_coef[2])
        fit_payload.update(
            {
                "hybrid_beta": round(hybrid_beta, 4),
                "hybrid_kappa": round(hybrid_kappa, 6),
                "hybrid_r2": round(_log_score(logs, hybrid_design @ hybrid_coef), 4),
                "fit_hybrid": np.exp(hybrid_design @ hybrid_coef).tolist(),
                "alpha_eff": [
                    round(hybrid_beta + hybrid_kappa * float(radius), 6)
                    for radius in fit_radii
                ],
            }
        )
    else:
        fit_payload.update(
            {
                "hybrid_beta": None,
                "hybrid_kappa": None,
                "hybrid_r2": None,
                "fit_hybrid": None,
                "alpha_eff": None,
            }
        )

    result.update(fit_payload)
    return result
