"""Shared low-level lattice basis reduction (LLL) and exact SVP/CVP primitives.

This internal geometry module provides provably complete shortest-vector (SVP)
and closest-vector (CVP) lattice search in arbitrary low dimensions using
Lenstra--Lenstra--Lovasz (LLL) basis reduction followed by Fincke--Pohst sphere
enumeration. It has no upward dependencies within ``qten`` so ``boundary.py``,
``decay.py``, and ``bands/sampling.py`` can share one canonical implementation.
"""

from __future__ import annotations

import math

import numpy as np


def _normalize_basis_scale(
    mat: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Scale ``mat`` by an exact power of 2 so ``max(|mat|) in [0.5, 1.0)``.

    Returns ``(scaled, scale, inv_scale)`` where ``scaled = mat * inv_scale``
    and ``mat = scaled * scale`` (bit-exact in IEEE-754 float64). Returns
    ``scale == 0.0`` for an all-zero matrix.
    """
    arr = np.asarray(mat, dtype=np.float64)
    if arr.size == 0:
        return arr.copy(), 1.0, 1.0
    if not np.all(np.isfinite(arr)):
        raise ValueError("Lattice basis contains non-finite entries.")
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return arr.copy(), 0.0, 1.0
    _, exp = math.frexp(max_abs)
    scale = math.ldexp(1.0, exp)
    inv_scale = math.ldexp(1.0, -exp)
    return arr * inv_scale, scale, inv_scale


def _validate_nonneg_radius(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a finite real number >= 0, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return out


def _gram_schmidt(
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unnormalized Gram--Schmidt orthogonalization of columns of ``basis``."""
    d = int(basis.shape[1])
    b_star = np.zeros_like(basis, dtype=np.float64)
    mu = np.eye(d, dtype=np.float64)
    norm2 = np.zeros(d, dtype=np.float64)
    for i in range(d):
        v = basis[:, i].astype(np.float64, copy=True)
        for j in range(i):
            if norm2[j] > 0.0:
                mu[i, j] = float(np.dot(basis[:, i], b_star[:, j]) / norm2[j])
                v = v - mu[i, j] * b_star[:, j]
        b_star[:, i] = v
        norm2[i] = float(np.dot(v, v))
    return b_star, mu, norm2


def lll_reduce(
    basis: np.ndarray, *, delta: float = 0.99
) -> tuple[np.ndarray, np.ndarray]:
    """LLL-reduce column lattice basis ``B``, returning ``(B_red, U)`` with ``B_red = B @ U``."""
    b_mat = np.asarray(basis, dtype=np.float64)
    d = int(b_mat.shape[1])
    u_mat = np.eye(d, dtype=np.int64)
    if d <= 1:
        return b_mat.copy(), u_mat
    b_norm, scale, _inv = _normalize_basis_scale(b_mat)
    if scale == 0.0:
        return b_mat.copy(), u_mat
    b_red = b_norm.copy()
    _, mu, norm2 = _gram_schmidt(b_red)
    k = 1
    max_iters = max(200, 500 * d * d)
    iters = 0
    while k < d and iters < max_iters:
        iters += 1
        for j in range(k - 1, -1, -1):
            q = int(np.rint(mu[k, j]))
            if q != 0:
                b_red[:, k] -= q * b_red[:, j]
                u_mat[:, k] -= q * u_mat[:, j]
                _, mu, norm2 = _gram_schmidt(b_red)
        if norm2[k] >= (delta - mu[k, k - 1] ** 2) * norm2[k - 1]:
            k += 1
        else:
            b_red[:, [k, k - 1]] = b_red[:, [k - 1, k]]
            u_mat[:, [k, k - 1]] = u_mat[:, [k - 1, k]]
            _, mu, norm2 = _gram_schmidt(b_red)
            k = max(k - 1, 1)
    return b_red * scale, u_mat


def qr_positive_diag(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QR factorization with strictly non-negative upper-triangular diagonal."""
    q_mat, r_mat = np.linalg.qr(mat)
    diag = np.diag(r_mat)
    signs = np.where(diag < 0.0, -1.0, 1.0)
    return q_mat * signs[None, :], r_mat * signs[:, None]


def shortest_nonzero_lattice_length(supercell: np.ndarray) -> float:
    """Provably complete SVP shortest nonzero lattice vector length via LLL + sphere enum."""
    sc = np.asarray(supercell, dtype=np.float64)
    d = int(sc.shape[1])
    if d == 0:
        return 0.0
    sc_norm, scale, _inv = _normalize_basis_scale(sc)
    if scale == 0.0:
        return 0.0
    if d == 1:
        return float(np.linalg.norm(sc_norm[:, 0])) * scale
    l_red, _ = lll_reduce(sc_norm)
    _q, r_mat = qr_positive_diag(l_red)
    diag = np.diag(r_mat)
    if np.any(diag <= 1e-14 * float(np.max(np.abs(l_red)) or 1.0)):
        return 0.0

    best_sq = min(float(np.dot(l_red[:, j], l_red[:, j])) for j in range(d))
    z = np.zeros(d, dtype=np.int64)

    def _enum(level: int, partial_sq: float) -> None:
        nonlocal best_sq
        rem = best_sq - partial_sq
        if rem < -1e-15:
            return
        rhs = 0.0
        for k in range(level + 1, d):
            rhs += float(r_mat[level, k]) * float(z[k])
        r_ii = float(r_mat[level, level])
        center = -rhs / r_ii
        radius = math.sqrt(max(0.0, rem)) / r_ii + 1e-12
        lo = int(math.ceil(center - radius))
        hi = int(math.floor(center + radius))
        for zi in range(lo, hi + 1):
            z[level] = zi
            coord = r_ii * float(zi) + rhs
            next_sq = partial_sq + coord * coord
            if next_sq > best_sq * (1.0 + 1e-12) + 1e-18:
                continue
            if level == 0:
                if np.any(z != 0):
                    vec = l_red @ z.astype(np.float64)
                    exact_sq = float(np.dot(vec, vec))
                    if exact_sq < best_sq:
                        best_sq = exact_sq
            else:
                _enum(level - 1, next_sq)
        z[level] = 0

    _enum(d - 1, 0.0)
    return math.sqrt(max(0.0, best_sq)) * scale


def _babai_shifts_batch(
    r_mat: np.ndarray, targets_q: np.ndarray
) -> np.ndarray | None:
    """Compute vectorized Babai integer shifts ``(d, n_pts)``, or ``None`` on int64 risk."""
    d, n_pts = int(targets_q.shape[0]), int(targets_q.shape[1])
    z_babai = np.zeros((d, n_pts), dtype=np.int64)
    limit = 1e12
    for i in range(d - 1, -1, -1):
        acc = targets_q[i].copy()
        if i + 1 < d:
            acc = acc + r_mat[i, i + 1 :] @ z_babai[i + 1 :].astype(np.float64)
        raw = -acc / float(r_mat[i, i])
        if not np.all(np.isfinite(raw)) or (
            raw.size > 0 and float(np.max(np.abs(raw))) > limit
        ):
            return None
        z_babai[i] = np.rint(raw).astype(np.int64)
    return z_babai


def _enumerate_sphere_offsets(
    r_mat: np.ndarray,
    radius: float,
    *,
    max_points: int = 512,
) -> np.ndarray | None:
    """Enumerate all ``dz in Z^d`` with ``||r_mat @ dz||_2 <= radius``, capped at ``max_points``."""
    d = int(r_mat.shape[0])
    if not math.isfinite(radius) or radius < 0.0:
        return None
    bound_sq = radius * radius
    if not math.isfinite(bound_sq):
        return None
    z_work = np.zeros(d, dtype=np.int64)
    hits: list[np.ndarray] = []
    aborted = False

    def _enum(level: int, partial_sq: float) -> None:
        nonlocal aborted
        if aborted:
            return
        rem = bound_sq - partial_sq
        if rem < -1e-15:
            return
        rhs = 0.0
        for k in range(level + 1, d):
            rhs += float(r_mat[level, k]) * float(z_work[k])
        r_ii = float(r_mat[level, level])
        center = -rhs / r_ii
        span = math.sqrt(max(0.0, rem)) / r_ii + 1e-12
        lo_f = center - span
        hi_f = center + span
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            aborted = True
            return
        if hi_f - lo_f > float(max_points) + 16.0:
            aborted = True
            return
        lo = int(math.ceil(lo_f))
        hi = int(math.floor(hi_f))
        for zi in range(lo, hi + 1):
            if aborted:
                return
            z_work[level] = zi
            coord = r_ii * float(zi) + rhs
            next_sq = partial_sq + coord * coord
            if next_sq > bound_sq * (1.0 + 1e-12) + 1e-18:
                continue
            if level == 0:
                hits.append(z_work.copy())
                if len(hits) > max_points:
                    aborted = True
                    return
            else:
                _enum(level - 1, next_sq)
        z_work[level] = 0

    _enum(d - 1, 0.0)
    if aborted or not hits:
        return None
    return np.stack(hits, axis=0)


def closest_lattice_shifts(
    supercell: np.ndarray,
    targets_cart: np.ndarray,
    *,
    prefer_zero_tie: bool = True,
) -> np.ndarray:
    """Return integer shifts ``M`` of shape ``(D, n)`` minimizing ``||v_j + L m_j||_2``.

    ``supercell`` has shape ``(D, D)`` (columns are lattice generators) and
    ``targets_cart`` has shape ``(D, n)``. Uses LLL reduction + Babai bound +
    Fincke--Pohst sphere enumeration so results are provably exact for
    arbitrary sheared lattices and arbitrary target displacements.
    """
    sc = np.asarray(supercell, dtype=np.float64)
    if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
        raise ValueError(f"supercell must be square (D, D), got {sc.shape}.")
    targets = np.asarray(targets_cart, dtype=np.float64)
    if targets.ndim == 1:
        targets = targets.reshape(-1, 1)
    if targets.ndim != 2 or targets.shape[0] != sc.shape[0]:
        raise ValueError(
            f"targets_cart must have shape (D, n) matching supercell {sc.shape}, got {targets.shape}."
        )
    d, n_pts = int(targets.shape[0]), int(targets.shape[1])
    if n_pts == 0:
        return np.zeros((d, 0), dtype=np.int64)
    sc_norm, scale, inv_scale = _normalize_basis_scale(sc)
    if scale == 0.0:
        raise ValueError("Supercell basis is rank-deficient.")
    targets_norm = targets * inv_scale
    if not np.all(np.isfinite(targets_norm)):
        raise ValueError("Scaled target coordinates are non-finite.")
    l_red, u_mat = lll_reduce(sc_norm)
    q_mat, r_mat = qr_positive_diag(l_red)
    diag = np.diag(r_mat)
    if np.any(diag <= 1e-14 * float(np.max(np.abs(l_red)) or 1.0)):
        raise ValueError("Supercell basis is rank-deficient.")

    targets_q = q_mat.T @ targets_norm
    shifts_out = np.empty((d, n_pts), dtype=np.int64)

    # Fast exact batched path: by triangle inequality, any shift improving on the
    # Babai point satisfies ||L_red (z - z_babai)||_2 <= 2 * max_j ||res_babai_j||_2.
    z_babai_all = _babai_shifts_batch(r_mat, targets_q)
    if z_babai_all is not None:
        res_babai = targets_norm + l_red @ z_babai_all.astype(np.float64)
        res_sq_max = float(np.max(np.sum(res_babai * res_babai, axis=0)))
        r_babai = math.sqrt(max(0.0, res_sq_max))
        r_sphere = 2.0 * r_babai * (1.0 + 1e-12) + 1e-9
        dz_arr = _enumerate_sphere_offsets(r_mat, r_sphere, max_points=512)
        if dz_arr is not None:
            dz_cart = l_red @ dz_arr.T.astype(np.float64)  # (d, M)
            m_cnt = int(dz_arr.shape[0])
            chunk = max(64, min(n_pts, (4 * 1024 * 1024) // max(1, d * m_cnt)))
            for st in range(0, n_pts, chunk):
                en = min(n_pts, st + chunk)
                res_c = res_babai[:, st:en]
                zb_c = z_babai_all[:, st:en]
                cand = res_c[:, :, None] + dz_cart[:, None, :]
                sq = np.einsum("dbm,dbm->bm", cand, cand)
                best_m = np.argmin(sq, axis=1)
                best_sq = sq[np.arange(en - st), best_m]
                z_best = zb_c + dz_arr[best_m].T
                if prefer_zero_tie:
                    v0_sq = np.sum(targets_norm[:, st:en] ** 2, axis=0)
                    zero_mask = v0_sq <= best_sq + 1e-18
                    if np.any(zero_mask):
                        z_best[:, zero_mask] = 0
                shifts_out[:, st:en] = u_mat @ z_best
            return shifts_out

    z_work = np.zeros(d, dtype=np.int64)
    for col in range(n_pts):
        v = targets_norm[:, col]
        y = targets_q[:, col]
        z_babai = np.zeros(d, dtype=np.int64)
        for i in range(d - 1, -1, -1):
            acc = float(y[i])
            for k in range(i + 1, d):
                acc += float(r_mat[i, k]) * float(z_babai[k])
            z_babai[i] = int(np.rint(-acc / float(r_mat[i, i])))
        v0_sq = float(np.dot(v, v))
        vb = v + l_red @ z_babai.astype(np.float64)
        vb_sq = float(np.dot(vb, vb))
        if prefer_zero_tie and v0_sq <= vb_sq + 1e-18:
            z_best = np.zeros(d, dtype=np.int64)
            best_sq = v0_sq
        else:
            z_best = z_babai.copy()
            best_sq = vb_sq

        def _enum_cvp(level: int, partial_sq: float) -> None:
            nonlocal best_sq, z_best
            rem = best_sq - partial_sq
            if rem < -1e-15:
                return
            rhs = float(y[level])
            for k in range(level + 1, d):
                rhs += float(r_mat[level, k]) * float(z_work[k])
            r_ii = float(r_mat[level, level])
            center = -rhs / r_ii
            radius = math.sqrt(max(0.0, rem)) / r_ii + 1e-12
            lo = int(math.ceil(center - radius))
            hi = int(math.floor(center + radius))
            for zi in range(lo, hi + 1):
                z_work[level] = zi
                coord = r_ii * float(zi) + rhs
                next_sq = partial_sq + coord * coord
                if next_sq > best_sq * (1.0 + 1e-12) + 1e-18:
                    continue
                if level == 0:
                    cand = v + l_red @ z_work.astype(np.float64)
                    exact_sq = float(np.dot(cand, cand))
                    if exact_sq + 1e-18 < best_sq:
                        best_sq = exact_sq
                        z_best = z_work.copy()
                    elif (
                        prefer_zero_tie
                        and not np.any(z_work)
                        and exact_sq <= best_sq + 1e-18
                    ):
                        best_sq = exact_sq
                        z_best = z_work.copy()
                else:
                    _enum_cvp(level - 1, next_sq)
            z_work[level] = 0

        _enum_cvp(d - 1, 0.0)
        shifts_out[:, col] = u_mat @ z_best
    return shifts_out


def wigner_seitz_candidate_shifts(
    supercell: np.ndarray,
    targets_cart: np.ndarray,
    *,
    extra_radius: float = 0.0,
) -> np.ndarray:
    """Return symmetric integer shifts ``(n_shifts, D)`` guaranteed to contain all WS minima.

    Collects every exact CVP shift (including all distance ties within
    ``extra_radius`` to accommodate intra-cell orbital offsets) for every
    column of ``targets_cart``, plus its negation so the candidate set is
    strictly inversion-closed (``m in S <=> -m in S``).
    """
    sc = np.asarray(supercell, dtype=np.float64)
    if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
        raise ValueError(f"supercell must be square (D, D), got {sc.shape}.")
    targets = np.asarray(targets_cart, dtype=np.float64)
    if targets.ndim == 1:
        targets = targets.reshape(-1, 1)
    if targets.ndim != 2 or targets.shape[0] != sc.shape[0]:
        raise ValueError(
            f"targets_cart must have shape (D, n) matching supercell {sc.shape}, got {targets.shape}."
        )
    d, n_pts = int(targets.shape[0]), int(targets.shape[1])
    pad_raw = _validate_nonneg_radius(extra_radius, "extra_radius")
    sc_norm, scale, inv_scale = _normalize_basis_scale(sc)
    if scale == 0.0:
        raise ValueError("Supercell basis is rank-deficient.")
    l_red, u_mat = lll_reduce(sc_norm)
    q_mat, r_mat = qr_positive_diag(l_red)
    diag = np.diag(r_mat)
    if np.any(diag <= 1e-14 * float(np.max(np.abs(l_red)) or 1.0)):
        raise ValueError("Supercell basis is rank-deficient.")

    # Always include the standard {-1, 0, 1}^d shifts in both original and LLL frames.
    unit_cube = np.stack(
        np.meshgrid(*([(-1, 0, 1)] * d), indexing="ij"), axis=-1
    ).reshape(-1, d)
    seen: set[tuple[int, ...]] = {tuple(int(x) for x in row) for row in unit_cube}
    for row in unit_cube:
        m = u_mat @ row
        seen.add(tuple(int(x) for x in m))
        seen.add(tuple(int(-x) for x in m))

    if n_pts == 0:
        return np.array(sorted(seen), dtype=np.int64)

    targets_norm = targets * inv_scale
    pad = pad_raw * inv_scale
    if not np.all(np.isfinite(targets_norm)) or not math.isfinite(pad):
        raise ValueError("Scaled target coordinates or extra_radius are non-finite.")
    targets_q = q_mat.T @ targets_norm

    z_babai_all = _babai_shifts_batch(r_mat, targets_q)
    if z_babai_all is not None:
        res_babai = targets_norm + l_red @ z_babai_all.astype(np.float64)
        r_j = np.sqrt(np.maximum(0.0, np.sum(res_babai * res_babai, axis=0)))
        r_bound_j = r_j + 2.0 * pad + 1e-9
        r_sphere = (2.0 * float(np.max(r_j)) + 2.0 * pad + 1e-9) * (1.0 + 1e-12) + 1e-9
        dz_arr = _enumerate_sphere_offsets(r_mat, r_sphere, max_points=512)
        if dz_arr is not None:
            dz_cart = l_red @ dz_arr.T.astype(np.float64)
            m_cnt = int(dz_arr.shape[0])
            chunk = max(64, min(n_pts, (4 * 1024 * 1024) // max(1, d * m_cnt)))
            for st in range(0, n_pts, chunk):
                en = min(n_pts, st + chunk)
                cand = res_babai[:, st:en, None] + dz_cart[:, None, :]
                sq = np.einsum("dbm,dbm->bm", cand, cand)
                thresh_sq = (r_bound_j[st:en, None] ** 2) * (1.0 + 1e-12) + 1e-18
                hit_cols, hit_m = np.nonzero(sq <= thresh_sq)
                if hit_cols.size > 0:
                    z_hits = (z_babai_all[:, st + hit_cols] + dz_arr[hit_m].T).T
                    z_uniq = np.unique(z_hits, axis=0)
                    m_uniq = z_uniq @ u_mat.T
                    for row in m_uniq.tolist():
                        tup = tuple(row)
                        seen.add(tup)
                        seen.add(tuple(-x for x in tup))
            return np.array(sorted(seen), dtype=np.int64)

    z_work = np.zeros(d, dtype=np.int64)
    for col in range(n_pts):
        v = targets_norm[:, col]
        y = targets_q[:, col]
        z_babai = np.zeros(d, dtype=np.int64)
        for i in range(d - 1, -1, -1):
            acc = float(y[i])
            for k in range(i + 1, d):
                acc += float(r_mat[i, k]) * float(z_babai[k])
            z_babai[i] = int(np.rint(-acc / float(r_mat[i, i])))
        vb = v + l_red @ z_babai.astype(np.float64)
        # Triangle inequality: for any orbital shift s with ||s|| <= pad,
        # min_m ||v + s + L m|| <= ||v + L m_0|| + pad, so any minimizing m
        # satisfies ||v + L m|| <= ||v + L m_0|| + 2 * pad.
        r_bound = math.sqrt(max(0.0, float(np.dot(vb, vb)))) + 2.0 * pad + 1e-9
        bound_sq = r_bound * r_bound

        def _enum_all(level: int, partial_sq: float) -> None:
            rem = bound_sq - partial_sq
            if rem < -1e-15:
                return
            rhs = float(y[level])
            for k in range(level + 1, d):
                rhs += float(r_mat[level, k]) * float(z_work[k])
            r_ii = float(r_mat[level, level])
            center = -rhs / r_ii
            radius = math.sqrt(max(0.0, rem)) / r_ii + 1e-12
            lo = int(math.ceil(center - radius))
            hi = int(math.floor(center + radius))
            for zi in range(lo, hi + 1):
                z_work[level] = zi
                coord = r_ii * float(zi) + rhs
                next_sq = partial_sq + coord * coord
                if next_sq > bound_sq * (1.0 + 1e-12) + 1e-18:
                    continue
                if level == 0:
                    m = u_mat @ z_work
                    tup = tuple(int(x) for x in m)
                    seen.add(tup)
                    seen.add(tuple(-x for x in tup))
                else:
                    _enum_all(level - 1, next_sq)
            z_work[level] = 0

        _enum_all(d - 1, 0.0)

    return np.array(sorted(seen), dtype=np.int64)


def enumerate_lattice_points_within_radius(
    basis: np.ndarray,
    target_cart: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Return all integer vectors ``m`` of shape ``(n_hits, D)`` with ``||target + basis @ m||_2 <= radius``.

    Uses LLL reduction + positive-diagonal QR + exact Fincke--Pohst sphere
    enumeration so sheared lattices never miss short off-axis neighbors.
    """
    b_mat = np.asarray(basis, dtype=np.float64)
    if b_mat.ndim != 2 or b_mat.shape[0] != b_mat.shape[1]:
        raise ValueError(f"basis must be square (D, D), got {b_mat.shape}.")
    d = int(b_mat.shape[0])
    target = np.asarray(target_cart, dtype=np.float64).reshape(-1)
    if target.shape != (d,):
        raise ValueError(
            f"target_cart must have length {d} matching basis {b_mat.shape}, got {target.shape}."
        )
    r_val = _validate_nonneg_radius(radius, "radius")

    b_norm, scale, inv_scale = _normalize_basis_scale(b_mat)
    if scale == 0.0:
        raise ValueError("Lattice basis is rank-deficient.")
    target_norm = target * inv_scale
    r_norm = r_val * inv_scale
    if not np.all(np.isfinite(target_norm)) or not math.isfinite(r_norm):
        raise ValueError("Scaled target_cart or radius is non-finite.")

    l_red, u_mat = lll_reduce(b_norm)
    q_mat, r_mat = qr_positive_diag(l_red)
    diag = np.diag(r_mat)
    if np.any(diag <= 1e-14 * float(np.max(np.abs(l_red)) or 1.0)):
        raise ValueError("Lattice basis is rank-deficient.")

    y = q_mat.T @ target_norm
    r_eff = r_norm * (1.0 + 1e-12) + 1e-12
    bound_sq = r_eff * r_eff
    z_work = np.zeros(d, dtype=np.int64)
    hits: list[np.ndarray] = []

    def _enum(level: int, partial_sq: float) -> None:
        rem = bound_sq - partial_sq
        if rem < -1e-15:
            return
        rhs = float(y[level])
        for k in range(level + 1, d):
            rhs += float(r_mat[level, k]) * float(z_work[k])
        r_ii = float(r_mat[level, level])
        center = -rhs / r_ii
        span = math.sqrt(max(0.0, rem)) / r_ii + 1e-12
        lo = int(math.ceil(center - span))
        hi = int(math.floor(center + span))
        for zi in range(lo, hi + 1):
            z_work[level] = zi
            coord = r_ii * float(zi) + rhs
            next_sq = partial_sq + coord * coord
            if next_sq > bound_sq * (1.0 + 1e-12) + 1e-18:
                continue
            if level == 0:
                disp = target_norm + l_red @ z_work.astype(np.float64)
                if float(np.dot(disp, disp)) <= bound_sq:
                    hits.append((u_mat @ z_work).copy())
            else:
                _enum(level - 1, next_sq)
        z_work[level] = 0

    _enum(d - 1, 0.0)
    if not hits:
        return np.zeros((0, d), dtype=np.int64)
    return np.stack(hits, axis=0)


def shortest_directional_ws_span(
    supercell: np.ndarray, unit: np.ndarray
) -> float:
    """Streaming O(1)-memory exact ``min_{G != 0} |G|^2 / |u · G|`` via half-ball Fincke--Pohst."""
    sc = np.asarray(supercell, dtype=np.float64)
    if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
        raise ValueError(f"supercell must be square (D, D), got {sc.shape}.")
    d = int(sc.shape[1])
    u = np.asarray(unit, dtype=np.float64).reshape(-1)
    if u.shape != (d,) or not np.all(np.isfinite(u)):
        raise ValueError(f"unit must be a finite vector of length {d}, got {u.shape}.")
    sc_norm, scale, _inv = _normalize_basis_scale(sc)
    if scale == 0.0:
        raise ValueError("Supercell basis is rank-deficient.")
    l_red, _ = lll_reduce(sc_norm)
    q_mat, r_mat = qr_positive_diag(l_red)
    diag = np.diag(r_mat)
    if np.any(diag <= 1e-14 * float(np.max(np.abs(l_red)) or 1.0)):
        raise ValueError("Supercell basis is rank-deficient.")

    best = float("inf")
    for col in range(d):
        vec = l_red[:, col]
        v_norm = float(np.linalg.norm(vec))
        dot = abs(float(u @ vec))
        if dot > 1e-14 * v_norm:
            best = min(best, float(vec @ vec) / dot)
    if not np.isfinite(best):
        raise RuntimeError("No supercell vector projects onto the requested axis.")

    # Every strictly improving nonzero lattice vector G (up to sign G <-> -G) with u . G > 0
    # satisfies ||G - (best / 2) u||_2 < best / 2.
    z_work = np.zeros(d, dtype=np.int64)
    while True:
        start_best = best
        radius = 0.5 * start_best
        center_vec = radius * u
        y = q_mat.T @ (-center_vec)
        r_eff = radius * (1.0 + 1e-12) + 1e-12
        bound_sq = r_eff * r_eff
        restarted = False

        def _enum(level: int, partial_sq: float) -> None:
            nonlocal best, restarted
            if restarted:
                return
            rem = bound_sq - partial_sq
            if rem < -1e-15:
                return
            rhs = float(y[level])
            for k in range(level + 1, d):
                rhs += float(r_mat[level, k]) * float(z_work[k])
            r_ii = float(r_mat[level, level])
            center = -rhs / r_ii
            span = math.sqrt(max(0.0, rem)) / r_ii + 1e-12
            lo = int(math.ceil(center - span))
            hi = int(math.floor(center + span))
            for zi in range(lo, hi + 1):
                if restarted:
                    return
                z_work[level] = zi
                coord = r_ii * float(zi) + rhs
                next_sq = partial_sq + coord * coord
                if next_sq > bound_sq * (1.0 + 1e-12) + 1e-18:
                    continue
                if level == 0:
                    if np.any(z_work != 0):
                        vec = l_red @ z_work.astype(np.float64)
                        g_sq = float(np.dot(vec, vec))
                        dot = float(u @ vec)
                        if dot > 1e-14 * math.sqrt(g_sq):
                            cand = g_sq / dot
                            if cand < best:
                                best = cand
                                if best < 0.5 * start_best:
                                    restarted = True
                                    return
                else:
                    _enum(level - 1, next_sq)
            z_work[level] = 0

        _enum(d - 1, 0.0)
        if not restarted:
            break
    return float(best * scale)


__all__ = [
    "closest_lattice_shifts",
    "enumerate_lattice_points_within_radius",
    "lll_reduce",
    "qr_positive_diag",
    "shortest_directional_ws_span",
    "shortest_nonzero_lattice_length",
    "wigner_seitz_candidate_shifts",
]
