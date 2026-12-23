r"""
Smooth spectral filter specifications and tensor-aware spectral projectors.

Filter specs define scalar weight functions :math:`g(s)` evaluated on signed
spectral distance :math:`s` from the Fermi level (or chemical potential ``mu``):

- For ``side="occupied"``, :math:`s = \mu - E` (positive on occupied states).
- For ``side="empty"``, :math:`s = E - \mu` (positive on unoccupied states).
- For ``side="signed"``, :math:`s = E - \mu` directly.

Scalar regularity vs. real-space Wannier locality
-------------------------------------------------
Each :class:`FilterSpec` characterizes the mathematical regularity and vanishing
order of the scalar kernel :math:`g(s)` at the node/gap :math:`s = 0`:

- ``one_sided_gaussian`` (:math:`1 - e^{-(s/\delta)^2}` for :math:`s > 0`):
  strictly one-sided, :math:`C^1` at :math:`s = 0`, vanishing order :math:`2`.
- ``one_sided_p4`` (:math:`1 - e^{-(s/\delta)^4}` for :math:`s > 0`):
  strictly one-sided, :math:`C^3` at :math:`s = 0`, vanishing order :math:`4`.
- ``gevrey2`` (:math:`\sigma((s/\delta)^2 - (\delta/s)^2)` for :math:`s > 0`):
  strictly one-sided, :math:`C^\infty`-flat at :math:`s = 0` with canonical
  smooth evaluation (no discontinuous logit floor).
- ``erfc_shift`` (:math:`(1 - e^{-(s/\delta)^2}) \cdot \tfrac{1}{2}\operatorname{erfc}(-(s - s_0)/(\sqrt{2}\sigma))`):
  two-sided analytic (entire), vanishing order :math:`2` at :math:`s = 0`.

Scalar kernel smoothness controls spectral weighting at :math:`E = \mu`, whereas
final real-space Wannier localization also depends on Hamiltonian
:math:`H(\mathbf{k})` regularity, topological obstructions (such as nonzero
Chern numbers or nodal band crossings), subspace disentanglement, and gauge
optimization.
"""

from __future__ import annotations

import math
import numbers
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self, cast

import torch

from ..linalg._parallel import batched_cpu_linalg
from ..linalg.ops import (
    _align_square_operator,
    _batch_axis_matches,
    _common_torch_device,
    hermitize,
)
from ..linalg.tensors import Tensor
from ..symbolics import StateSpace, same_rays


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, complex)) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a real positive number, got {type(value).__name__}."
        )
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    return out


def _validate_finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, complex)) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a real finite number, got {type(value).__name__}."
        )
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be a positive integer, got {type(value).__name__}."
        )
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return int(value)


_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_FLOAT64_TINY = math.ldexp(1.0, -1022)

# Exact 5-point Gauss-Legendre rule on [-1/2, 1/2], weights summing to 1.0.
_GL5_BETA_M = math.sqrt(5.0 - 2.0 * math.sqrt(10.0 / 7.0)) / 3.0
_GL5_BETA_P = math.sqrt(5.0 + 2.0 * math.sqrt(10.0 / 7.0)) / 3.0
_GL5_WT_M = (322.0 + 13.0 * math.sqrt(70.0)) / 1800.0
_GL5_WT_P = (322.0 - 13.0 * math.sqrt(70.0)) / 1800.0
_GL5_NODES: tuple[float, ...] = (
    -0.5 * _GL5_BETA_P,
    -0.5 * _GL5_BETA_M,
    0.0,
    0.5 * _GL5_BETA_M,
    0.5 * _GL5_BETA_P,
)
_GL5_WEIGHTS: tuple[float, ...] = (
    _GL5_WT_P,
    _GL5_WT_M,
    128.0 / 450.0,
    _GL5_WT_M,
    _GL5_WT_P,
)


def _is_integer_tensor(tensor: torch.Tensor) -> bool:
    """Return ``True`` for signed or unsigned integer tensors (excluding ``bool``)."""
    return (
        (not tensor.is_floating_point())
        and (not tensor.is_complex())
        and (tensor.dtype != torch.bool)
    )


def _check_supported_integer(tensor: torch.Tensor, name: str) -> None:
    """Reject unsigned 64-bit integer values exceeding signed ``int64`` range."""
    if tensor.dtype == torch.uint64 and tensor.numel() > 0:
        if bool((tensor.view(torch.int64) < 0).any().item()):
            raise OverflowError(
                f"{name} contains uint64 values exceeding signed int64 max ({_INT64_MAX})."
            )


def _pow_int(base: torch.Tensor, exp: int) -> torch.Tensor:
    """Compute ``base ** exp`` for non-negative integer ``exp``."""
    if exp == 0:
        return torch.ones_like(base)
    if exp == 1:
        return base
    if exp == 2:
        return base.square()
    if exp == 4:
        b2 = base.square()
        return b2.square()
    return base.pow(exp)


def _expm1_neg_over_x(t: torch.Tensor) -> torch.Tensor:
    """Evaluate ``(1 - exp(-t)) / t`` stably across ``t == 0`` and large ``t``."""
    small = t.abs() <= 1e-3
    t_small = torch.where(small, t, torch.zeros_like(t))
    poly = 1.0 - t_small * (
        0.5
        - t_small
        * (
            1.0 / 6.0
            - t_small * (1.0 / 24.0 - t_small * (1.0 / 120.0 - t_small / 720.0))
        )
    )
    t_large = torch.where(small, torch.ones_like(t), t)
    direct = -torch.expm1(-t_large) / t_large
    return torch.where(small, poly, direct)


def _safe_opposite_diff_ratio(
    num: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Evaluate ``num / (a - b)`` without intermediate overflow when ``a - b`` exceeds ``fmax``."""
    diff = a - b
    ovf = torch.isfinite(a) & torch.isfinite(b) & torch.isinf(diff)
    if bool(ovf.any().item()):
        a_ovf = torch.where(ovf, a, torch.ones_like(a))
        b_ovf = torch.where(ovf, b, torch.zeros_like(b))
        n_ovf = torch.where(ovf, num, torch.zeros_like(num))
        ratio_ovf = (0.25 * n_ovf) / (0.25 * a_ovf - 0.25 * b_ovf)
        diff_safe = torch.where(ovf, torch.ones_like(diff), diff)
        ratio_dir = num / diff_safe
        return torch.where(ovf, ratio_ovf, ratio_dir)
    return num / diff


def _needs_param_f64_promotion(
    out_dtype: torch.dtype,
    *,
    pos_scales: tuple[float, ...],
    finite_params: tuple[float, ...] = (),
) -> bool:
    if out_dtype in (torch.float16, torch.bfloat16):
        return True
    if out_dtype != torch.float64:
        finfo = torch.finfo(out_dtype)
        if any(scale < finfo.tiny or scale > finfo.max for scale in pos_scales):
            return True
        if any(abs(param) > finfo.max for param in finite_params):
            return True
    return False


def _prepare_signed_input(
    signed_distance: torch.Tensor,
    *,
    pos_scales: tuple[float, ...],
    finite_params: tuple[float, ...] = (),
) -> tuple[torch.Tensor, torch.dtype, float]:
    """Promote integer / low-precision / extreme-scale inputs safely."""
    if not isinstance(signed_distance, torch.Tensor):
        raise TypeError(
            "evaluate_signed expects a torch.Tensor, "
            f"got {type(signed_distance).__name__}."
        )
    if signed_distance.is_complex() or signed_distance.dtype == torch.bool:
        raise TypeError(
            f"Spectral filters require a real numeric tensor, got {signed_distance.dtype}."
        )
    _check_supported_integer(signed_distance, "signed_distance")

    out_dtype = (
        signed_distance.dtype if signed_distance.is_floating_point() else torch.float64
    )
    promote_f64 = _needs_param_f64_promotion(
        out_dtype, pos_scales=pos_scales, finite_params=finite_params
    )

    work_dtype = torch.float64 if promote_f64 else out_dtype
    s_w = (
        signed_distance
        if signed_distance.dtype == work_dtype
        else signed_distance.to(dtype=work_dtype)
    )
    z_lo = -math.log(torch.finfo(work_dtype).tiny) + 92.0
    return s_w, out_dtype, z_lo


def _prepare_signed_pair(
    s_row: torch.Tensor,
    s_col: torch.Tensor,
    *,
    pos_scales: tuple[float, ...],
    finite_params: tuple[float, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.dtype, float]:
    """Validate, broadcast, and promote paired signed-distance tensors."""
    if not isinstance(s_row, torch.Tensor) or not isinstance(s_col, torch.Tensor):
        raise TypeError("divided_difference_signed expects torch.Tensor inputs.")
    if s_row.is_complex() or s_row.dtype == torch.bool:
        raise TypeError(
            f"Spectral filters require a real numeric tensor, got {s_row.dtype}."
        )
    if s_col.is_complex() or s_col.dtype == torch.bool:
        raise TypeError(
            f"Spectral filters require a real numeric tensor, got {s_col.dtype}."
        )
    if s_row.device != s_col.device:
        raise ValueError(
            f"s_row and s_col must be on the same device ({s_row.device} vs {s_col.device})."
        )
    _check_supported_integer(s_row, "s_row")
    _check_supported_integer(s_col, "s_col")

    r_out = s_row.dtype if s_row.is_floating_point() else torch.float64
    c_out = s_col.dtype if s_col.is_floating_point() else torch.float64
    out_dtype = torch.promote_types(r_out, c_out)
    promote_f64 = _needs_param_f64_promotion(
        out_dtype, pos_scales=pos_scales, finite_params=finite_params
    )
    work_dtype = torch.float64 if promote_f64 else out_dtype
    r_b, c_b = torch.broadcast_tensors(s_row, s_col)
    r_w = r_b if r_b.dtype == work_dtype else r_b.to(dtype=work_dtype)
    c_w = c_b if c_b.dtype == work_dtype else c_b.to(dtype=work_dtype)
    z_lo = -math.log(torch.finfo(work_dtype).tiny) + 92.0
    return r_w, c_w, out_dtype, z_lo


def _align_leading_axes(
    tensor: Tensor[Any], target_dims: tuple[StateSpace[Any], ...], fn_name: str
) -> Tensor[Any]:
    """Align leading symbolic axes onto ``target_dims`` without materializing K."""
    cur = tensor
    for ax, target_dim in enumerate(target_dims):
        cur_dim = cur.dims[ax]
        if cur_dim is target_dim or _batch_axis_matches(target_dim, cur_dim):
            continue
        try:
            cur = cur.align(ax, target_dim)
        except ValueError as exc:
            raise ValueError(
                f"{fn_name}: axis {ax} is incompatible with target StateSpace."
            ) from exc
    return cur


@dataclass(frozen=True)
class FilterSpec(ABC):
    """Abstract immutable specification for a scalar spectral filter kernel."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical filter identifier."""

    @property
    @abstractmethod
    def support(self) -> Literal["one_sided", "cross_gap"]:
        """Support class: strictly one-sided (``s > 0``) or cross-gap analytic."""

    @property
    @abstractmethod
    def regularity(self) -> str:
        """Scalar kernel regularity class at ``s = 0``."""

    @property
    @abstractmethod
    def zero_order(self) -> int | float:
        """Leading vanishing order of ``g(s)`` as ``s -> 0+`` (or ``s -> 0``)."""

    @property
    def is_one_sided(self) -> bool:
        """Return ``True`` when the kernel vanishes identically for ``s <= 0``."""
        return self.support == "one_sided"

    @property
    @abstractmethod
    def _pos_scales(self) -> tuple[float, ...]:
        """Positive finite energy-scale parameters of this filter."""

    @property
    def _finite_params(self) -> tuple[float, ...]:
        """Optional finite energy-offset parameters of this filter."""
        return ()

    @abstractmethod
    def to_config(self) -> dict[str, Any]:
        """Return a JSON-serializable config dict matching :meth:`from_config`."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Reconstruct a :class:`FilterSpec` from a dictionary created by :meth:`to_config`."""
        if not isinstance(config, Mapping):
            raise TypeError(
                f"Filter config must be a mapping, got {type(config).__name__}."
            )
        unknown = set(config.keys()) - _ALLOWED_CONFIG_KEYS
        if unknown:
            raise ValueError(f"Unknown filter config keys: {sorted(unknown)}.")
        if "kind" not in config or "delta" not in config:
            raise ValueError("Filter config must contain 'kind' and 'delta'.")
        spec = filter_spec(
            config["kind"],
            delta=config["delta"],
            shift=config.get("shift", 0.0),
            sigma=config.get("sigma", None),
        )
        if not isinstance(spec, cls):
            raise ValueError(
                f"Config specifies {type(spec).__name__}, expected {cls.__name__}."
            )
        return spec

    @abstractmethod
    def rescaled(self, factor: float) -> FilterSpec:
        """Return an equivalent filter spec with energy scales multiplied by ``factor``."""

    @abstractmethod
    def evaluate_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        """Evaluate scalar filter weights on raw real tensor ``signed_distance``."""

    @abstractmethod
    def derivative_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        """Evaluate analytical derivative ``g'(s)`` on raw real tensor ``signed_distance``."""

    @abstractmethod
    def divided_difference_signed(
        self, s_row: torch.Tensor, s_col: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate exact/stable divided difference ``(g(s_row) - g(s_col)) / (s_row - s_col)``."""


@dataclass(frozen=True)
class OneSidedPowerFilter(FilterSpec):
    r"""Strictly one-sided power-exponential filter ``1 - exp(-(s / delta)^p)``."""

    delta: float
    power: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "delta", _validate_positive_finite(self.delta, "delta")
        )
        object.__setattr__(self, "power", _validate_positive_int(self.power, "power"))

    @property
    def name(self) -> str:
        if self.power == 2:
            return "one_sided_gaussian"
        return f"one_sided_p{self.power}"

    @property
    def support(self) -> Literal["one_sided", "cross_gap"]:
        return "one_sided"

    @property
    def regularity(self) -> str:
        return f"C^{self.power - 1}"

    @property
    def zero_order(self) -> int | float:
        return self.power

    @property
    def _pos_scales(self) -> tuple[float, ...]:
        return (self.delta,)

    def to_config(self) -> dict[str, Any]:
        return {"kind": self.name, "delta": self.delta}

    def rescaled(self, factor: float) -> OneSidedPowerFilter:
        f = _validate_positive_finite(factor, "factor")
        return OneSidedPowerFilter(
            delta=_validate_positive_finite(self.delta * f, "delta * factor"),
            power=self.power,
        )

    def evaluate_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        s_w, out_dtype, z_lo = _prepare_signed_input(
            signed_distance, pos_scales=(self.delta,)
        )
        p = self.power
        x = s_w / self.delta
        x_max = z_lo ** (1.0 / p)
        nan = torch.isnan(s_w)
        mid = (x > 0.0) & (x < x_max)
        hi = x >= x_max

        x_safe = torch.where(mid, x, torch.zeros_like(x))
        xp = _pow_int(x_safe, p)

        val_mid = -torch.expm1(-xp)
        out_w = torch.where(
            mid,
            val_mid,
            torch.where(hi, torch.ones_like(x), torch.zeros_like(x)),
        )
        out_w = torch.where(nan, s_w, out_w)
        return out_w if out_dtype == s_w.dtype else out_w.to(dtype=out_dtype)

    def derivative_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        s_w, out_dtype, z_lo = _prepare_signed_input(
            signed_distance, pos_scales=(self.delta,)
        )
        p = self.power
        if p == 1 and bool((s_w == 0.0).any().item()):
            raise ValueError(
                "OneSidedPowerFilter with power=1 is not differentiable at the spectral cutoff s == 0."
            )
        x = s_w / self.delta
        x_max = z_lo ** (1.0 / p)
        nan = torch.isnan(s_w)
        mid = (x > 0.0) & (x < x_max)
        x_safe = torch.where(mid, x, torch.zeros_like(x))
        xp_m1 = _pow_int(x_safe, p - 1)
        xp = xp_m1 * x_safe if p > 1 else x_safe
        val_mid = (float(p) * xp_m1 * torch.exp(-xp)) / self.delta
        out_w = torch.where(mid, val_mid, torch.zeros_like(x))
        out_w = torch.where(nan, s_w, out_w)
        return out_w if out_dtype == s_w.dtype else out_w.to(dtype=out_dtype)

    def divided_difference_signed(
        self, s_row: torch.Tensor, s_col: torch.Tensor
    ) -> torch.Tensor:
        r_w, c_w, out_dtype, z_lo = _prepare_signed_pair(
            s_row, s_col, pos_scales=(self.delta,)
        )
        p = self.power
        if p == 1 and bool(((r_w == 0.0) & (c_w == 0.0)).any().item()):
            raise ValueError(
                "OneSidedPowerFilter with power=1 is not differentiable at the spectral cutoff s == 0."
            )
        nan = torch.isnan(r_w) | torch.isnan(c_w)
        r_clean = torch.where(nan, torch.zeros_like(r_w), r_w)
        c_clean = torch.where(nan, torch.zeros_like(c_w), c_w)

        s_min = torch.minimum(r_clean, c_clean)
        s_max = torch.maximum(r_clean, c_clean)
        u = s_min / self.delta
        v = s_max / self.delta
        x_max = z_lo ** (1.0 / p)

        both_pos_mid = (u > 0.0) & (v < x_max)
        u_bp = torch.where(both_pos_mid, u, torch.zeros_like(u))
        v_bp = torch.where(both_pos_mid, v, torch.zeros_like(v))
        if p == 1:
            poly_bp = torch.ones_like(u_bp)
        elif p == 2:
            poly_bp = u_bp + v_bp
        else:
            poly_bp = torch.zeros_like(u_bp)
            for k in range(p):
                poly_bp = poly_bp + _pow_int(v_bp, p - 1 - k) * _pow_int(u_bp, k)
        t_bp = (v_bp - u_bp) * poly_bp
        dd_bp = (
            (poly_bp * _expm1_neg_over_x(t_bp)) * torch.exp(-_pow_int(u_bp, p))
        ) / self.delta

        straddle_hi = (u > 0.0) & (u < x_max) & (v >= x_max)
        u_sh = torch.where(straddle_hi, u, torch.zeros_like(u))
        ds_sh = torch.where(straddle_hi, s_max - s_min, torch.ones_like(s_max))
        dd_sh = torch.exp(-_pow_int(u_sh, p)) / ds_sh

        straddle_z_mid = (u <= 0.0) & (v > 0.0) & (v < x_max)
        s_max_zm = torch.where(straddle_z_mid, s_max, torch.ones_like(s_max))
        s_min_zm = torch.where(straddle_z_mid, s_min, torch.zeros_like(s_min))
        v_zm = torch.where(straddle_z_mid, v, torch.zeros_like(v))
        ratio_zm = _safe_opposite_diff_ratio(s_max_zm, s_max_zm, s_min_zm)
        vp_m1_zm = _pow_int(v_zm, p - 1)
        vp_zm = vp_m1_zm * v_zm if p > 1 else v_zm
        dd_zm = (ratio_zm * (vp_m1_zm * _expm1_neg_over_x(vp_zm))) / self.delta

        straddle_z_hi = (u <= 0.0) & (v >= x_max)
        s_max_zh = torch.where(straddle_z_hi, s_max, torch.ones_like(s_max))
        s_min_zh = torch.where(straddle_z_hi, s_min, torch.zeros_like(s_min))
        dd_zh = _safe_opposite_diff_ratio(torch.ones_like(s_max_zh), s_max_zh, s_min_zh)

        out_w = torch.zeros_like(u)
        out_w = torch.where(both_pos_mid, dd_bp, out_w)
        out_w = torch.where(straddle_hi, dd_sh, out_w)
        out_w = torch.where(straddle_z_mid, dd_zm, out_w)
        out_w = torch.where(straddle_z_hi, dd_zh, out_w)
        out_w = torch.where(nan, r_w + c_w, out_w)
        return out_w if out_dtype == r_w.dtype else out_w.to(dtype=out_dtype)


@dataclass(frozen=True)
class Gevrey2Filter(FilterSpec):
    r"""Strictly one-sided canonical :math:`C^\infty` Gevrey-2 filter."""

    delta: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "delta", _validate_positive_finite(self.delta, "delta")
        )

    @property
    def name(self) -> str:
        return "gevrey2"

    @property
    def support(self) -> Literal["one_sided", "cross_gap"]:
        return "one_sided"

    @property
    def regularity(self) -> str:
        return "C^inf"

    @property
    def zero_order(self) -> int | float:
        return math.inf

    @property
    def _pos_scales(self) -> tuple[float, ...]:
        return (self.delta,)

    def to_config(self) -> dict[str, Any]:
        return {"kind": self.name, "delta": self.delta}

    def rescaled(self, factor: float) -> Gevrey2Filter:
        f = _validate_positive_finite(factor, "factor")
        return Gevrey2Filter(
            delta=_validate_positive_finite(self.delta * f, "delta * factor")
        )

    def evaluate_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        s_w, out_dtype, z_lo = _prepare_signed_input(
            signed_distance, pos_scales=(self.delta,)
        )
        x = s_w / self.delta
        x_min = 1.0 / math.sqrt(z_lo)
        x_max = math.sqrt(z_lo)
        nan = torch.isnan(s_w)
        mid = (x > x_min) & (x < x_max)
        hi = x >= x_max

        # Use 1.0 (not 0.0) on masked entries so 1 / x_safe^2 never divides by zero.
        x_safe = torch.where(mid, x, torch.ones_like(x))
        x2 = x_safe.square()
        val_mid = torch.sigmoid(x2 - 1.0 / x2)
        out_w = torch.where(
            mid,
            val_mid,
            torch.where(hi, torch.ones_like(x), torch.zeros_like(x)),
        )
        out_w = torch.where(nan, s_w, out_w)
        return out_w if out_dtype == s_w.dtype else out_w.to(dtype=out_dtype)

    def derivative_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        s_w, out_dtype, z_lo = _prepare_signed_input(
            signed_distance, pos_scales=(self.delta,)
        )
        x = s_w / self.delta
        x_min = 1.0 / math.sqrt(z_lo)
        x_max = math.sqrt(z_lo)
        nan = torch.isnan(s_w)
        mid = (x > x_min) & (x < x_max)
        x_safe = torch.where(mid, x, torch.ones_like(x))
        x2 = x_safe.square()
        eta = x2 - 1.0 / x2
        d_eta = 2.0 * (x_safe + 1.0 / (x2 * x_safe))
        val_mid = ((torch.sigmoid(eta) * torch.sigmoid(-eta)) * d_eta) / self.delta
        out_w = torch.where(mid, val_mid, torch.zeros_like(x))
        out_w = torch.where(nan, s_w, out_w)
        return out_w if out_dtype == s_w.dtype else out_w.to(dtype=out_dtype)

    def divided_difference_signed(
        self, s_row: torch.Tensor, s_col: torch.Tensor
    ) -> torch.Tensor:
        r_w, c_w, out_dtype, z_lo = _prepare_signed_pair(
            s_row, s_col, pos_scales=(self.delta,)
        )
        nan = torch.isnan(r_w) | torch.isnan(c_w)
        r_clean = torch.where(nan, torch.zeros_like(r_w), r_w)
        c_clean = torch.where(nan, torch.zeros_like(c_w), c_w)

        s_min = torch.minimum(r_clean, c_clean)
        s_max = torch.maximum(r_clean, c_clean)
        u = s_min / self.delta
        v = s_max / self.delta
        x_min = 1.0 / math.sqrt(z_lo)
        x_max = math.sqrt(z_lo)

        both_mid = (u > x_min) & (v < x_max)
        u_bm = torch.where(both_mid, u, torch.ones_like(u))
        v_bm = torch.where(both_mid, v, torch.ones_like(v))
        u2_bm = u_bm.square()
        v2_bm = v_bm.square()
        eta_u = u2_bm - 1.0 / u2_bm
        eta_v = v2_bm - 1.0 / v2_bm
        q_bm = (v_bm + u_bm) * (1.0 + 1.0 / (u2_bm * v2_bm))
        t_bm = (v_bm - u_bm) * q_bm
        dd_bm = (
            (torch.sigmoid(eta_v) * torch.sigmoid(-eta_u))
            * (q_bm * _expm1_neg_over_x(t_bm))
        ) / self.delta

        lo_mid = (u <= x_min) & (v > x_min) & (v < x_max)
        s_max_lm = torch.where(lo_mid, s_max, torch.full_like(s_max, self.delta))
        s_min_lm = torch.where(lo_mid, s_min, torch.zeros_like(s_min))
        v_lm = torch.where(lo_mid, v, torch.ones_like(v))
        v2_lm = v_lm.square()
        dd_lm = _safe_opposite_diff_ratio(
            torch.sigmoid(v2_lm - 1.0 / v2_lm), s_max_lm, s_min_lm
        )

        mid_hi = (u > x_min) & (u < x_max) & (v >= x_max)
        u_mh = torch.where(mid_hi, u, torch.ones_like(u))
        u2_mh = u_mh.square()
        ds_mh = torch.where(mid_hi, s_max - s_min, torch.ones_like(s_max))
        dd_mh = torch.sigmoid(-(u2_mh - 1.0 / u2_mh)) / ds_mh

        span_all = (u <= x_min) & (v >= x_max)
        s_max_sa = torch.where(span_all, s_max, torch.ones_like(s_max))
        s_min_sa = torch.where(span_all, s_min, torch.zeros_like(s_min))
        dd_sa = _safe_opposite_diff_ratio(torch.ones_like(s_max_sa), s_max_sa, s_min_sa)

        out_w = torch.zeros_like(u)
        out_w = torch.where(both_mid, dd_bm, out_w)
        out_w = torch.where(lo_mid, dd_lm, out_w)
        out_w = torch.where(mid_hi, dd_mh, out_w)
        out_w = torch.where(span_all, dd_sa, out_w)
        out_w = torch.where(nan, r_w + c_w, out_w)
        return out_w if out_dtype == r_w.dtype else out_w.to(dtype=out_dtype)


@dataclass(frozen=True)
class ErfcShiftFilter(FilterSpec):
    r"""Entire cross-gap node-zeroed shifted erfc filter."""

    delta: float
    sigma: float
    shift: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "delta", _validate_positive_finite(self.delta, "delta")
        )
        object.__setattr__(
            self, "sigma", _validate_positive_finite(self.sigma, "sigma")
        )
        object.__setattr__(self, "shift", _validate_finite(self.shift, "shift"))

    @property
    def name(self) -> str:
        return "erfc_shift"

    @property
    def support(self) -> Literal["one_sided", "cross_gap"]:
        return "cross_gap"

    @property
    def regularity(self) -> str:
        return "entire"

    @property
    def zero_order(self) -> int | float:
        return 2

    @property
    def _pos_scales(self) -> tuple[float, ...]:
        return (self.delta, self.sigma)

    @property
    def _finite_params(self) -> tuple[float, ...]:
        return (self.shift,)

    def to_config(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "delta": self.delta,
            "sigma": self.sigma,
            "shift": self.shift,
        }

    def rescaled(self, factor: float) -> ErfcShiftFilter:
        f = _validate_positive_finite(factor, "factor")
        return ErfcShiftFilter(
            delta=_validate_positive_finite(self.delta * f, "delta * factor"),
            sigma=_validate_positive_finite(self.sigma * f, "sigma * factor"),
            shift=_validate_finite(self.shift * f, "shift * factor"),
        )

    def _erfc_v(self, s_clean: torch.Tensor) -> torch.Tensor:
        sqrt2 = math.sqrt(2.0)
        inv_sqrt2 = 1.0 / sqrt2
        finfo = torch.finfo(s_clean.dtype)
        same_sign = (s_clean >= 0.0) == (self.shift >= 0.0)

        # Same-sign s and shift never overflow upon subtraction; substitute exact
        # shift outside same_sign so autograd keeps exact s == shift derivatives.
        s_same = torch.where(same_sign, s_clean, torch.full_like(s_clean, self.shift))
        diff_same = s_same - self.shift
        if self.sigma <= 0.5 * finfo.max:
            v_same = -diff_same / (sqrt2 * self.sigma)
        else:
            v_same = -(diff_same / self.sigma) * inv_sqrt2

        # Opposite-sign cannot suffer cancellation; only halve extreme large terms
        # when sigma >= 4 * tiny so subnormal arguments never underflow prematurely.
        s_opp = torch.where(same_sign, torch.zeros_like(s_clean), s_clean)
        if self.sigma >= 4.0 * finfo.tiny:
            need_half = (~same_sign) & (
                (s_opp.abs() > 0.25 * finfo.max)
                | (abs(self.shift) > 0.25 * finfo.max)
                | (self.sigma > 0.5 * finfo.max)
            )
            s_opp_half = torch.where(need_half, s_opp, torch.zeros_like(s_opp))
            v_opp_half = -(0.5 * s_opp_half - 0.5 * self.shift) / (
                inv_sqrt2 * self.sigma
            )
            s_opp_dir = torch.where(need_half, torch.zeros_like(s_opp), s_opp)
            v_opp_dir = -(s_opp_dir - self.shift) / (sqrt2 * self.sigma)
            v_opp = torch.where(need_half, v_opp_half, v_opp_dir)
        else:
            v_opp = -((s_opp - self.shift) / self.sigma) * inv_sqrt2

        return torch.where(same_sign, v_same, v_opp)

    @staticmethod
    def _node_factor(u: torch.Tensor, x_max_g: float) -> torch.Tensor:
        u_mid = u.abs() < x_max_g
        u_safe = torch.where(u_mid, u, torch.zeros_like(u))
        return torch.where(u_mid, -torch.expm1(-u_safe.square()), torch.ones_like(u))

    @staticmethod
    def _erfc_factor(v: torch.Tensor, x_max_g: float) -> torch.Tensor:
        v_mid = v.abs() < x_max_g
        v_hi = v <= -x_max_g
        v_safe = torch.where(v_mid, v, torch.zeros_like(v))
        return torch.where(
            v_mid,
            0.5 * torch.erfc(v_safe),
            torch.where(v_hi, torch.ones_like(v), torch.zeros_like(v)),
        )

    def evaluate_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        s_w, out_dtype, z_lo = _prepare_signed_input(
            signed_distance,
            pos_scales=(self.delta, self.sigma),
            finite_params=(self.shift,),
        )
        x_max_g = math.sqrt(z_lo)
        nan = torch.isnan(s_w)
        s_clean = torch.where(nan, torch.zeros_like(s_w), s_w)

        node_fac = self._node_factor(s_clean / self.delta, x_max_g)
        erfc_fac = self._erfc_factor(self._erfc_v(s_clean), x_max_g)
        out_w = torch.where(nan, s_w, node_fac * erfc_fac)
        return out_w if out_dtype == s_w.dtype else out_w.to(dtype=out_dtype)

    def derivative_signed(self, signed_distance: torch.Tensor) -> torch.Tensor:
        s_w, out_dtype, z_lo = _prepare_signed_input(
            signed_distance,
            pos_scales=(self.delta, self.sigma),
            finite_params=(self.shift,),
        )
        x_max_g = math.sqrt(z_lo)
        nan = torch.isnan(s_w)
        s_clean = torch.where(nan, torch.zeros_like(s_w), s_w)
        finfo = torch.finfo(s_w.dtype)

        u = s_clean / self.delta
        u_mid = u.abs() < x_max_g
        u_safe = torch.where(u_mid, u, torch.zeros_like(u))
        node_fac = torch.where(
            u_mid, -torch.expm1(-u_safe.square()), torch.ones_like(u)
        )
        a_prime_raw = (2.0 * u_safe * torch.exp(-u_safe.square())) / self.delta
        a_prime = torch.where(u_mid, a_prime_raw, torch.zeros_like(u))

        v = self._erfc_v(s_clean)
        v_mid = v.abs() < x_max_g
        v_safe = torch.where(v_mid, v, torch.zeros_like(v))
        erfc_fac = self._erfc_factor(v, x_max_g)
        sqrt2pi = math.sqrt(2.0 * math.pi)
        exp_v = torch.exp(-v_safe.square())
        if self.sigma <= finfo.max / sqrt2pi:
            b_prime_raw = exp_v / (sqrt2pi * self.sigma)
        else:
            b_prime_raw = (exp_v / self.sigma) / sqrt2pi
        b_prime = torch.where(v_mid, b_prime_raw, torch.zeros_like(v))

        out_w = torch.where(nan, s_w, a_prime * erfc_fac + node_fac * b_prime)
        return out_w if out_dtype == s_w.dtype else out_w.to(dtype=out_dtype)

    def divided_difference_signed(
        self, s_row: torch.Tensor, s_col: torch.Tensor
    ) -> torch.Tensor:
        r_w, c_w, out_dtype, z_lo = _prepare_signed_pair(
            s_row,
            s_col,
            pos_scales=(self.delta, self.sigma),
            finite_params=(self.shift,),
        )
        x_max_g = math.sqrt(z_lo)
        nan = torch.isnan(r_w) | torch.isnan(c_w)
        r_clean = torch.where(nan, torch.zeros_like(r_w), r_w)
        c_clean = torch.where(nan, torch.zeros_like(c_w), c_w)
        finfo = torch.finfo(r_w.dtype)

        u_r = r_clean / self.delta
        u_c = c_clean / self.delta
        a_r = self._node_factor(u_r, x_max_g)
        a_c = self._node_factor(u_c, x_max_g)

        abs_min = torch.minimum(r_clean.abs(), c_clean.abs()) / self.delta
        abs_max = torch.maximum(r_clean.abs(), c_clean.abs()) / self.delta
        both_mid_a = abs_max < x_max_g
        ur_bm = torch.where(both_mid_a, u_r, torch.zeros_like(u_r))
        uc_bm = torch.where(both_mid_a, u_c, torch.zeros_like(u_c))
        amin_bm = torch.where(both_mid_a, abs_min, torch.zeros_like(abs_min))
        amax_bm = torch.where(both_mid_a, abs_max, torch.zeros_like(abs_max))
        t_a = (amax_bm - amin_bm) * (amax_bm + amin_bm)
        d_a_bm = (
            ((ur_bm + uc_bm) * _expm1_neg_over_x(t_a)) * torch.exp(-amin_bm.square())
        ) / self.delta

        one_sat_a = (abs_min < x_max_g) & (abs_max >= x_max_g)
        sign_sat = torch.where(
            r_clean.abs() >= c_clean.abs(),
            torch.ones_like(r_clean),
            -torch.ones_like(r_clean),
        )
        amin_os = torch.where(one_sat_a, abs_min, torch.zeros_like(abs_min))
        numer_os = sign_sat * torch.exp(-amin_os.square())
        r_os = torch.where(one_sat_a, r_clean, torch.ones_like(r_clean))
        c_os = torch.where(one_sat_a, c_clean, torch.zeros_like(c_clean))
        d_a_os = _safe_opposite_diff_ratio(numer_os, r_os, c_os)

        d_a = torch.where(
            both_mid_a,
            d_a_bm,
            torch.where(one_sat_a, d_a_os, torch.zeros_like(r_clean)),
        )

        v_r = self._erfc_v(r_clean)
        v_c = self._erfc_v(c_clean)
        b_r = self._erfc_factor(v_r, x_max_g)
        b_c = self._erfc_factor(v_c, x_max_g)

        dv = torch.where(
            (r_clean == c_clean) | (v_r == v_c),
            torch.zeros_like(v_r),
            v_c - v_r,
        )
        dv_abs = dv.abs()
        v_min_abs = torch.minimum(v_r.abs(), v_c.abs())
        v_min_active = v_min_abs < (x_max_g + 0.5)
        v_min_in = torch.where(v_min_active, v_min_abs, torch.zeros_like(v_min_abs))
        gl_mask = v_min_active & ((dv_abs * (1.0 + v_min_in)) <= 0.25)
        vr_gl = torch.where(gl_mask, v_r, torch.zeros_like(v_r))
        dv_gl = torch.where(gl_mask, dv, torch.zeros_like(dv))
        vmid_gl = vr_gl + 0.5 * dv_gl
        avg_exp = torch.zeros_like(vmid_gl)
        for tau, weight in zip(_GL5_NODES, _GL5_WEIGHTS):
            pts = vmid_gl + tau * dv_gl
            avg_exp = avg_exp + weight * torch.exp(-pts.square())
        sqrt2pi = math.sqrt(2.0 * math.pi)
        if self.sigma <= finfo.max / sqrt2pi:
            d_b_gl = avg_exp / (sqrt2pi * self.sigma)
        else:
            d_b_gl = (avg_exp / self.sigma) / sqrt2pi

        far_v = (~gl_mask) & (dv_abs > 0.0)
        neg_pair = torch.where(v_r.abs() >= v_c.abs(), v_r < 0.0, v_c < 0.0)
        vr_far = torch.where(far_v, v_r, torch.zeros_like(v_r))
        vc_far = torch.where(far_v, v_c, torch.zeros_like(v_c))
        va_eff = torch.where(neg_pair, -vc_far, vr_far)
        vb_eff = torch.where(neg_pair, -vr_far, vc_far)
        erfc_diff = 0.5 * (torch.erfc(va_eff) - torch.erfc(vb_eff))
        r_far = torch.where(far_v, r_clean, torch.ones_like(r_clean))
        c_far = torch.where(far_v, c_clean, torch.zeros_like(c_clean))
        d_b_far = _safe_opposite_diff_ratio(erfc_diff, r_far, c_far)

        d_b = torch.where(
            gl_mask, d_b_gl, torch.where(far_v, d_b_far, torch.zeros_like(dv))
        )

        # Select the asymmetric product-rule ordering with smaller condition number
        # (non-negative endpoint weights a_*, b_* guarantee exact symmetry and minimal cancellation).
        q1 = d_a * b_r + a_c * d_b
        q2 = d_a * b_c + a_r * d_b
        c1 = d_a.abs() * b_r + a_c * d_b.abs()
        c2 = d_a.abs() * b_c + a_r * d_b.abs()
        raw_dd = torch.where(c1 < c2, q1, torch.where(c2 < c1, q2, 0.5 * q1 + 0.5 * q2))
        out_w = torch.where(nan, r_w + c_w, raw_dd)
        return out_w if out_dtype == r_w.dtype else out_w.to(dtype=out_dtype)


def one_sided_gaussian(delta: float) -> OneSidedPowerFilter:
    """Construct the :math:`C^1` one-sided Gaussian spectral filter."""
    return OneSidedPowerFilter(delta=delta, power=2)


def one_sided_p4(delta: float) -> OneSidedPowerFilter:
    """Construct the :math:`C^3` one-sided quartic exponential spectral filter."""
    return OneSidedPowerFilter(delta=delta, power=4)


def gevrey2(delta: float) -> Gevrey2Filter:
    r"""Construct the canonical :math:`C^\infty` one-sided Gevrey-2 spectral filter."""
    return Gevrey2Filter(delta=delta)


def erfc_shift(
    delta: float,
    *,
    shift: float = 0.0,
    sigma: float | None = None,
) -> ErfcShiftFilter:
    """Construct the entire cross-gap node-zeroed shifted ``erfc`` filter."""
    eff_sigma = delta if sigma is None else sigma
    return ErfcShiftFilter(delta=delta, sigma=eff_sigma, shift=shift)


_ALLOWED_CONFIG_KEYS = frozenset({"kind", "delta", "shift", "sigma"})
_POWER_NAME_RE = re.compile(r"one_sided_p([1-9][0-9]*)")


def filter_spec(
    kind: str,
    *,
    delta: float,
    shift: float = 0.0,
    sigma: float | None = None,
) -> FilterSpec:
    """Construct a :class:`FilterSpec` from its canonical name."""
    if not isinstance(kind, str):
        raise TypeError(f"kind must be a str, got {type(kind).__name__}.")
    if kind == "erfc_shift":
        return erfc_shift(delta, shift=shift, sigma=sigma)

    if sigma is not None:
        raise ValueError(f"sigma is only supported for 'erfc_shift', not {kind!r}.")
    shift_val = _validate_finite(shift, "shift")
    if shift_val != 0.0:
        raise ValueError(
            f"Nonzero shift is only supported for 'erfc_shift', not {kind!r}."
        )
    if kind == "one_sided_gaussian":
        return one_sided_gaussian(delta)
    if kind == "one_sided_p4":
        return one_sided_p4(delta)
    if kind == "gevrey2":
        return gevrey2(delta)
    match = _POWER_NAME_RE.fullmatch(kind)
    if match is not None:
        return OneSidedPowerFilter(delta=delta, power=int(match.group(1)))
    raise ValueError(
        f"Unknown filter kind {kind!r}; expected 'one_sided_gaussian', "
        "'one_sided_p<N>', 'gevrey2', or 'erfc_shift'."
    )


def _signed_distance_integer(
    e_raw: torch.Tensor,
    mu_int_tensor: torch.Tensor,
    *,
    side: Literal["occupied", "empty", "signed"],
) -> torch.Tensor:
    """Compute sign-aware difference before casting integer inputs to ``float64``.

    Same-sign ``int64`` differences cannot overflow and therefore preserve exact
    cancellation (e.g., ``(2**53 + 1) - 2**53 == 1``) when inputs fit in
    ``int64``. Opposite-sign inputs are cast to ``float64`` first to prevent
    signed integer overflow, so very large differences may still incur IEEE
    ``float64`` rounding.
    """
    e_i64, m_i64 = torch.broadcast_tensors(
        e_raw.to(dtype=torch.int64), mu_int_tensor.to(dtype=torch.int64)
    )
    same_sign = (e_i64 >= 0) == (m_i64 >= 0)
    e_same = torch.where(same_sign, e_i64, torch.zeros_like(e_i64))
    m_same = torch.where(same_sign, m_i64, torch.zeros_like(m_i64))
    diff_same = (m_same - e_same if side == "occupied" else e_same - m_same).to(
        torch.float64
    )
    e_f64 = e_i64.to(torch.float64)
    m_f64 = m_i64.to(torch.float64)
    diff_opp = (m_f64 - e_f64) if side == "occupied" else (e_f64 - m_f64)
    return torch.where(same_sign, diff_same, diff_opp)


def _safe_rescale_quarter(spec: FilterSpec) -> FilterSpec:
    """Return a 0.25x rescaled ``FilterSpec`` clamping tiny positive scales at normal floor."""
    if all(s >= 4.0 * _FLOAT64_TINY for s in spec._pos_scales):
        return spec.rescaled(0.25)
    if isinstance(spec, OneSidedPowerFilter):
        return OneSidedPowerFilter(
            delta=max(spec.delta * 0.25, _FLOAT64_TINY),
            power=spec.power,
        )
    if isinstance(spec, Gevrey2Filter):
        return Gevrey2Filter(delta=max(spec.delta * 0.25, _FLOAT64_TINY))
    if isinstance(spec, ErfcShiftFilter):
        return ErfcShiftFilter(
            delta=max(spec.delta * 0.25, _FLOAT64_TINY),
            sigma=max(spec.sigma * 0.25, _FLOAT64_TINY),
            shift=spec.shift * 0.25,
        )
    return spec.rescaled(0.25)


def _should_promote_float_subtraction(
    out_dtype: torch.dtype,
    spec: FilterSpec,
    e_tensor: torch.Tensor,
    *,
    mu_tensor: torch.Tensor | None = None,
    mu_scalar: float | None = None,
    scalar_mu_nonzero: bool = False,
) -> bool:
    if out_dtype in (torch.float16, torch.bfloat16):
        return True
    if out_dtype != torch.float32:
        return False
    if _needs_param_f64_promotion(
        out_dtype, pos_scales=spec._pos_scales, finite_params=spec._finite_params
    ):
        return True
    if scalar_mu_nonzero:
        return True
    finfo32 = torch.finfo(torch.float32)
    if mu_scalar is not None and abs(mu_scalar) > 0.25 * finfo32.max:
        return True
    if (
        e_tensor.numel() > 0
        and float(e_tensor.detach().abs().amax().item()) > 0.25 * finfo32.max
    ):
        return True
    if (
        mu_tensor is not None
        and mu_tensor.numel() > 0
        and float(mu_tensor.detach().abs().amax().item()) > 0.25 * finfo32.max
    ):
        return True
    return False


def _eval_weights_and_dd_float(
    e_val: torch.Tensor,
    mu_val: torch.Tensor | float,
    spec: FilterSpec,
    *,
    side: Literal["occupied", "empty", "signed"],
    out_dtype: torch.dtype,
    compute_dd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate filter weights (and optional Loewner divided differences) in floating point."""
    if isinstance(mu_val, torch.Tensor):
        signed = (mu_val - e_val) if side == "occupied" else (e_val - mu_val)
        ovf = torch.isfinite(e_val) & torch.isfinite(mu_val) & torch.isinf(signed)
    elif mu_val == 0.0:
        signed = -e_val if side == "occupied" else e_val
        ovf = None
    else:
        signed = (mu_val - e_val) if side == "occupied" else (e_val - mu_val)
        ovf = torch.isfinite(e_val) & torch.isinf(signed)

    ovf_any = ovf is not None and bool(ovf.any().item())
    side_sign = -1.0 if side == "occupied" else 1.0
    if not ovf_any:
        weights = spec.evaluate_signed(signed)
        if weights.dtype != out_dtype:
            weights = weights.to(dtype=out_dtype)
        if not compute_dd:
            return weights, None
        dd = side_sign * spec.divided_difference_signed(
            signed.unsqueeze(-1), signed.unsqueeze(-2)
        )
        return weights, dd

    assert ovf is not None
    e_q = 0.25 * e_val
    mu_q = 0.25 * mu_val
    signed_q = (mu_q - e_q) if side == "occupied" else (e_q - mu_q)
    spec_q = _safe_rescale_quarter(spec)
    finfo = torch.finfo(e_val.dtype)
    can_uniform_q = all(scale >= 4.0 * finfo.tiny for scale in spec._pos_scales)

    if bool(ovf.all().item()) and can_uniform_q:
        weights = spec_q.evaluate_signed(signed_q)
        if weights.dtype != out_dtype:
            weights = weights.to(dtype=out_dtype)
        if not compute_dd:
            return weights, None
        dd = (0.25 * side_sign) * spec_q.divided_difference_signed(
            signed_q.unsqueeze(-1), signed_q.unsqueeze(-2)
        )
        return weights, dd

    # Substitute a nonzero placeholder (-1.0) on overflowing entries so
    # OneSidedPowerFilter(power=1) does not raise on artificial s == 0 values.
    signed_safe = torch.where(ovf, torch.full_like(signed, -1.0), signed)
    w_norm = spec.evaluate_signed(signed_safe)
    w_ovf = spec_q.evaluate_signed(signed_q)
    weights = torch.where(ovf, w_ovf, w_norm)
    if weights.dtype != out_dtype:
        weights = weights.to(dtype=out_dtype)
    if not compute_dd:
        return weights, None

    if can_uniform_q:
        ovf_pair = ovf.unsqueeze(-1) | ovf.unsqueeze(-2)
        dd_norm = side_sign * spec.divided_difference_signed(
            signed_safe.unsqueeze(-1), signed_safe.unsqueeze(-2)
        )
        dd_ovf = (0.25 * side_sign) * spec_q.divided_difference_signed(
            signed_q.unsqueeze(-1), signed_q.unsqueeze(-2)
        )
        dd = torch.where(ovf_pair, dd_ovf, dd_norm)
        return weights, dd

    s_edge = torch.where(
        ovf,
        torch.copysign(torch.full_like(signed, 0.25 * finfo.max), signed_q),
        signed,
    )
    dd = side_sign * spec.divided_difference_signed(
        s_edge.unsqueeze(-1), s_edge.unsqueeze(-2)
    )
    return weights, dd


def spectral_weights(
    energies: Tensor[Any],
    spec: FilterSpec,
    *,
    side: Literal["occupied", "empty", "signed"] = "signed",
    mu: float | Tensor[Any] = 0.0,
) -> Tensor[Any]:
    """Evaluate a :class:`FilterSpec` on a real energy :class:`Tensor`.

    Notes
    -----
    - ``float16`` and ``bfloat16`` inputs (and out-of-range ``float32`` scales)
      are promoted to ``float64`` *before* subtracting ``mu`` so large opposite-sign
      shifts do not overflow to ``±inf`` prior to evaluating the kernel.
    - Pure integer ``(energies, mu)`` pairs within signed ``int64`` range use
      sign-aware subtraction, preserving exact same-sign cancellation when
      representable in ``int64`` and avoiding signed integer overflow; large
      opposite-sign or mixed integer/float differences are evaluated in
      IEEE ``float64`` and subject to 53-bit significand rounding.
    """
    if not isinstance(energies, Tensor):
        raise TypeError(
            f"energies must be a qten Tensor, got {type(energies).__name__}."
        )
    if not isinstance(spec, FilterSpec):
        raise TypeError(
            f"spec must be a FilterSpec instance, got {type(spec).__name__}."
        )
    if side not in ("occupied", "empty", "signed"):
        raise ValueError(
            f"side must be 'occupied', 'empty', or 'signed', got {side!r}."
        )

    e_raw = energies.data
    if e_raw.is_complex() or e_raw.dtype == torch.bool:
        raise TypeError(f"energies must be real numeric, got {e_raw.dtype}.")
    _check_supported_integer(e_raw, "energies")

    e_is_int = _is_integer_tensor(e_raw)
    e_out_dtype = e_raw.dtype if e_raw.is_floating_point() else torch.float64

    if isinstance(mu, Tensor):
        if mu.data.is_complex() or mu.data.dtype == torch.bool:
            raise TypeError(f"mu must be real numeric, got {mu.data.dtype}.")
        _check_supported_integer(mu.data, "mu")
        dev = _common_torch_device(energies, mu)
        e_rank = energies.rank()
        mu_rank = mu.rank()
        if mu_rank == 0:
            mu_t = mu.data
        elif e_rank >= 1 and mu_rank == e_rank - 1:
            mu_al = _align_leading_axes(mu, energies.dims[:-1], "spectral_weights")
            mu_t = mu_al.data.unsqueeze(-1)
        elif mu_rank == e_rank:
            if e_rank == 0:
                mu_t = mu.data
            else:
                mu_lead = _align_leading_axes(
                    mu, energies.dims[:-1], "spectral_weights"
                )
                last_e = energies.dims[-1]
                last_mu = mu_lead.dims[-1]
                if last_mu is last_e or _batch_axis_matches(last_e, last_mu):
                    mu_t = mu_lead.data
                elif same_rays(last_mu, last_e):
                    mu_t = mu_lead.align(-1, last_e).data
                elif int(last_mu.dim) == 1:
                    mu_t = mu_lead.data
                else:
                    raise ValueError(
                        "spectral_weights: trailing dimension of mu does not match "
                        f"energies ({last_mu.dim} vs {last_e.dim})."
                    )
        else:
            raise ValueError(
                f"spectral_weights: incompatible mu rank {mu_rank} for energies rank {e_rank}."
            )

        mu_on_dev = mu_t if mu_t.device == dev else mu_t.to(device=dev)
        e_on_dev = e_raw if e_raw.device == dev else e_raw.to(device=dev)
        mu_is_int = _is_integer_tensor(mu_on_dev)
        mu_out_dtype = (
            mu_on_dev.dtype if mu_on_dev.is_floating_point() else torch.float64
        )
        out_dtype = torch.promote_types(e_out_dtype, mu_out_dtype)

        if e_is_int and mu_is_int:
            signed = _signed_distance_integer(e_on_dev, mu_on_dev, side=side)
            weights = spec.evaluate_signed(signed)
            if weights.dtype != out_dtype:
                weights = weights.to(dtype=out_dtype)
        else:
            promote_f64 = _should_promote_float_subtraction(
                out_dtype, spec, e_on_dev, mu_tensor=mu_on_dev
            )
            work_dtype = torch.float64 if promote_f64 else out_dtype
            e_val = (
                e_on_dev
                if e_on_dev.dtype == work_dtype
                else e_on_dev.to(dtype=work_dtype)
            )
            mu_val = (
                mu_on_dev
                if mu_on_dev.dtype == work_dtype
                else mu_on_dev.to(dtype=work_dtype)
            )
            weights, _ = _eval_weights_and_dd_float(
                e_val,
                mu_val,
                spec,
                side=side,
                out_dtype=out_dtype,
                compute_dd=False,
            )
    else:
        out_dtype = e_out_dtype
        if (
            isinstance(mu, int)
            and not isinstance(mu, bool)
            and e_is_int
            and (_INT64_MIN <= mu <= _INT64_MAX)
        ):
            mu_i64 = torch.tensor(mu, dtype=torch.int64, device=e_raw.device)
            signed = _signed_distance_integer(e_raw, mu_i64, side=side)
            weights = spec.evaluate_signed(signed)
            if weights.dtype != out_dtype:
                weights = weights.to(dtype=out_dtype)
        else:
            mu_scalar = _validate_finite(mu, "mu")
            promote_f64 = _should_promote_float_subtraction(
                out_dtype,
                spec,
                e_raw,
                mu_scalar=mu_scalar,
                scalar_mu_nonzero=(mu_scalar != 0.0),
            )
            work_dtype = torch.float64 if promote_f64 else out_dtype
            e_val = e_raw if e_raw.dtype == work_dtype else e_raw.to(dtype=work_dtype)
            weights, _ = _eval_weights_and_dd_float(
                e_val,
                mu_scalar,
                spec,
                side=side,
                out_dtype=out_dtype,
                compute_dd=False,
            )

    return Tensor(data=weights, dims=energies.dims)


def _safe_hermitize_raw(mat: torch.Tensor) -> torch.Tensor:
    """Symmetrize ``0.5 * (mat + mat^H)`` without overflowing near ``fmax`` or underflowing subnormals."""
    if mat.numel() == 0 or not (mat.is_floating_point() or mat.is_complex()):
        return 0.5 * (mat + mat.mH)
    real_dtype = mat.real.dtype if mat.is_complex() else mat.dtype
    if real_dtype not in (torch.float32, torch.float64):
        return 0.5 * (mat + mat.mH)
    thresh = 0.25 * torch.finfo(real_dtype).max
    # Use componentwise abs for complex so (0.8*fmax + 0.8*fmax*j) triggers safely too.
    max_abs = (
        max(
            float(mat.detach().real.abs().amax().item()),
            float(mat.detach().imag.abs().amax().item()),
        )
        if mat.is_complex()
        else float(mat.detach().abs().amax().item())
    )
    if max_abs > thresh or not math.isfinite(max_abs):
        return 0.5 * mat + 0.5 * mat.mH
    return 0.5 * (mat + mat.mH)


def _hermitian_spectral_filter_eval(
    h_mat: torch.Tensor,
    mu_tensor: torch.Tensor | None,
    spec: FilterSpec,
    *,
    side: Literal["occupied", "empty", "signed"],
    mu_scalar: float,
    mu_scalar_nonzero: bool,
    hermitize_output: bool,
    compute_dd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, str | None]:
    """Compute filtered Hermitian matrix and optional Loewner divided differences."""
    orig_h_dtype = h_mat.dtype
    is_half_h = orig_h_dtype in (torch.float16, torch.bfloat16)
    h_work = h_mat.to(dtype=torch.float64) if is_half_h else h_mat
    h_sym = _safe_hermitize_raw(h_work)
    evals, evecs = batched_cpu_linalg(torch.linalg.eigh, h_sym)

    cutoff_error: str | None = None
    dd: torch.Tensor | None = None

    def _run_eval_dd(need_dd: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        if mu_tensor is None:
            out_w_dtype = evals.dtype
            promote_f64 = _should_promote_float_subtraction(
                out_w_dtype,
                spec,
                evals,
                mu_scalar=mu_scalar,
                scalar_mu_nonzero=mu_scalar_nonzero,
            )
            work_dtype = torch.float64 if promote_f64 else out_w_dtype
            e_val = evals if evals.dtype == work_dtype else evals.to(dtype=work_dtype)
            return _eval_weights_and_dd_float(
                e_val,
                mu_scalar,
                spec,
                side=side,
                out_dtype=out_w_dtype,
                compute_dd=need_dd,
            )

        mu_b = (
            mu_tensor.unsqueeze(-1)
            if (mu_tensor.ndim > 0 and mu_tensor.ndim == evals.ndim - 1)
            else mu_tensor
        )
        mu_out_dtype = (
            mu_tensor.dtype if mu_tensor.is_floating_point() else torch.float64
        )
        out_w_dtype = torch.promote_types(evals.dtype, mu_out_dtype)
        promote_f64 = _should_promote_float_subtraction(
            out_w_dtype, spec, evals, mu_tensor=mu_b
        )
        work_dtype = torch.float64 if promote_f64 else out_w_dtype
        e_val = evals if evals.dtype == work_dtype else evals.to(dtype=work_dtype)
        mu_val = mu_b if mu_b.dtype == work_dtype else mu_b.to(dtype=work_dtype)
        return _eval_weights_and_dd_float(
            e_val,
            mu_val,
            spec,
            side=side,
            out_dtype=out_w_dtype,
            compute_dd=need_dd,
        )

    if compute_dd:
        try:
            weights, dd = _run_eval_dd(True)
        except ValueError as exc:
            if isinstance(spec, OneSidedPowerFilter) and spec.power == 1:
                cutoff_error = str(exc)
                weights, _ = _run_eval_dd(False)
            else:
                raise
    else:
        weights, _ = _run_eval_dd(False)

    common_dtype = torch.promote_types(evecs.dtype, weights.dtype)
    v_data = evecs if evecs.dtype == common_dtype else evecs.to(dtype=common_dtype)
    w_data = (
        weights if weights.dtype == common_dtype else weights.to(dtype=common_dtype)
    )
    out = torch.matmul(v_data * w_data.unsqueeze(-2), v_data.mH)
    if hermitize_output:
        out = _safe_hermitize_raw(out)
    if is_half_h:
        if mu_tensor is None:
            target_op_dtype = orig_h_dtype
        else:
            mu_out_dtype = (
                mu_tensor.dtype if mu_tensor.is_floating_point() else torch.float64
            )
            target_op_dtype = torch.promote_types(orig_h_dtype, mu_out_dtype)
        if out.dtype != target_op_dtype:
            out = out.to(dtype=target_op_dtype)
    return out, evecs, dd, cutoff_error


class _HermitianSpectralFilterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h_mat: torch.Tensor,
        mu_tensor: torch.Tensor | None,
        spec: FilterSpec,
        side: Literal["occupied", "empty", "signed"],
        mu_scalar: float,
        mu_scalar_nonzero: bool,
        hermitize_output: bool,
    ) -> torch.Tensor:
        out, evecs, dd, cutoff_error = _hermitian_spectral_filter_eval(
            h_mat,
            mu_tensor,
            spec,
            side=side,
            mu_scalar=mu_scalar,
            mu_scalar_nonzero=mu_scalar_nonzero,
            hermitize_output=hermitize_output,
            compute_dd=True,
        )
        ctx.h_dtype = h_mat.dtype
        ctx.h_is_complex = bool(h_mat.is_complex())
        ctx.mu_shape = None if mu_tensor is None else tuple(mu_tensor.shape)
        ctx.mu_dtype = None if mu_tensor is None else mu_tensor.dtype
        ctx.cutoff_error = cutoff_error
        if cutoff_error is None:
            assert dd is not None
            ctx.save_for_backward(evecs, dd)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled() and any(ctx.needs_input_grad):
            raise NotImplementedError(
                "Higher-order differentiation (double backward) is not supported "
                "for spectral_filter."
            )
        if ctx.cutoff_error is not None:
            raise ValueError(ctx.cutoff_error)
        needs_h = bool(ctx.needs_input_grad[0])
        needs_mu = bool(ctx.needs_input_grad[1])
        if not (needs_h or needs_mu):
            return (None, None, None, None, None, None, None)

        evecs, dd = ctx.saved_tensors
        # Promote before symmetrizing so float16/bfloat16 grad_out cannot overflow.
        common_dtype = torch.promote_types(
            torch.promote_types(evecs.dtype, dd.dtype), grad_out.dtype
        )
        v_w = evecs if evecs.dtype == common_dtype else evecs.to(dtype=common_dtype)
        g_in = (
            grad_out
            if grad_out.dtype == common_dtype
            else grad_out.to(dtype=common_dtype)
        )
        g_w = _safe_hermitize_raw(g_in)
        dd_w = dd if dd.dtype == common_dtype else dd.to(dtype=common_dtype)

        grad_h: torch.Tensor | None = None
        grad_mu: torch.Tensor | None = None

        gv = torch.matmul(g_w, v_w)
        if needs_h:
            g_eig = torch.matmul(v_w.mH, gv)
            hadamard = dd_w * g_eig
            a_mat = torch.matmul(torch.matmul(v_w, hadamard), v_w.mH)
            a_sym = _safe_hermitize_raw(a_mat)
            grad_h = a_sym if ctx.h_is_complex else a_sym.real
            if grad_h.dtype != ctx.h_dtype:
                grad_h = grad_h.to(dtype=ctx.h_dtype)
            g_eig_diag = (
                torch.diagonal(g_eig, dim1=-2, dim2=-1).real if needs_mu else None
            )
        else:
            g_eig_diag = torch.sum(v_w.conj() * gv, dim=-2).real

        if needs_mu:
            assert g_eig_diag is not None
            dd_diag = torch.diagonal(dd_w, dim1=-2, dim2=-1).real
            elem_mu = -(dd_diag * g_eig_diag)
            mu_shape: tuple[int, ...] = ctx.mu_shape
            if len(mu_shape) == 0:
                raw_mu = elem_mu.sum()
            elif len(mu_shape) == elem_mu.ndim - 1:
                raw_mu = elem_mu.sum(dim=-1)
            else:
                raw_mu = elem_mu.sum(dim=-1, keepdim=True)
            if raw_mu.shape != mu_shape:
                reduce_dims = tuple(
                    ax
                    for ax, (cur_s, tgt_s) in enumerate(zip(raw_mu.shape, mu_shape))
                    if tgt_s == 1 and cur_s != 1
                )
                if reduce_dims:
                    raw_mu = raw_mu.sum(dim=reduce_dims, keepdim=True)
                raw_mu = raw_mu.reshape(mu_shape)
            grad_mu = (
                raw_mu
                if raw_mu.dtype == ctx.mu_dtype
                else raw_mu.to(dtype=ctx.mu_dtype)
            )

        return (grad_h, grad_mu, None, None, None, None, None)


def spectral_filter(
    operator: Tensor[Any],
    spec: FilterSpec,
    *,
    side: Literal["occupied", "empty", "signed"] = "occupied",
    mu: float | Tensor[Any] = 0.0,
    eigensystem: tuple[Tensor[Any], Tensor[Any]] | None = None,
    hermitize_output: bool = True,
    allow_partial: bool = False,
) -> Tensor[Any]:
    r"""Build the filtered Hermitian operator :math:`V \operatorname{diag}(g(s)) V^\dagger`.

    Notes
    -----
    - When ``eigensystem is None``, automatic differentiation uses a
      degeneracy-safe first-order Daleckii–Krein / Loewner divided-difference
      adjoint (avoiding ``eigh`` eigenvector division-by-zero at degenerate
      multiplets). Double backward (``create_graph=True``) raises
      ``NotImplementedError``.
    - ``float16`` and ``bfloat16`` operators are promoted to ``float64`` for
      eigendecomposition (because PyTorch CPU ``linalg.eigh`` does not implement
      half precision) and cast back to the promoted output dtype.
    - When a precomputed ``eigensystem`` is passed, native PyTorch autograd is
      preserved through ``eigensystem`` and ``mu``.

    Parameters
    ----------
    operator : Tensor
        Square Hermitian operator with trailing dimensions spanning the same
        ``HilbertSpace`` up to ray ordering.
    spec : FilterSpec
        Scalar spectral filter specification.
    side : Literal["occupied", "empty", "signed"], default="occupied"
        Signed distance convention relative to ``mu``.
    mu : float | Tensor, default=0.0
        Chemical potential. Must be band-uniform (a Python scalar, 0-D ``Tensor``,
        batch-shaped ``Tensor``, or ``Tensor`` with singleton trailing band axis
        of length 1) so the operator calculus remains unitary gauge-invariant
        inside degenerate eigenspaces.
    eigensystem : tuple[Tensor, Tensor] | None, default=None
        Optional precomputed ``(eigenvalues, eigenvectors)``. Must span all
        operator orbitals unless ``allow_partial=True``. Caller is responsible for
        eigenpair validity (:math:`H V = V \Lambda`, :math:`V^\dagger V = I`).
    hermitize_output : bool, default=True
        Whether to symmetrize the reconstructed operator via :func:`hermitize`.
    allow_partial : bool, default=False
        Permit a truncated precomputed ``eigensystem`` with fewer eigenvectors than
        operator orbitals, filtering strictly on the supplied subspace. Truncating
        inside a degenerate multiplet introduces gauge dependence even for
        scalar ``mu``.
    """
    if not isinstance(operator, Tensor):
        raise TypeError(
            f"operator must be a qten Tensor, got {type(operator).__name__}."
        )
    if not isinstance(spec, FilterSpec):
        raise TypeError(
            f"spec must be a FilterSpec instance, got {type(spec).__name__}."
        )
    if side not in ("occupied", "empty", "signed"):
        raise ValueError(
            f"side must be 'occupied', 'empty', or 'signed', got {side!r}."
        )
    if not isinstance(allow_partial, bool):
        raise TypeError(
            f"allow_partial must be a bool, got {type(allow_partial).__name__}."
        )

    target = _align_square_operator(operator, "spectral_filter")
    if target.data.dtype == torch.bool:
        raise TypeError("spectral_filter does not support boolean operator tensors.")
    row_dim = target.dims[-2]
    batch_dims = target.dims[:-2]

    if isinstance(mu, Tensor) and mu.rank() == target.rank() - 1:
        if int(mu.dims[-1].dim) != 1:
            raise ValueError(
                "spectral_filter requires a band-uniform chemical potential mu "
                "(scalar, 0-D Tensor, per-batch Tensor, or trailing dimension of size 1); "
                "band-dependent mu breaks unitary gauge invariance inside degenerate "
                "eigenspaces. Use spectral_weights with an explicit eigenbasis if "
                "basis-dependent weighting is intended."
            )

    if eigensystem is None:
        if not (target.data.is_floating_point() or target.data.is_complex()):
            _check_supported_integer(target.data, "operator")
            h_raw = target.data.to(dtype=torch.float64)
        else:
            h_raw = target.data

        mu_dev_tensor: torch.Tensor | None = None
        mu_scalar = 0.0
        mu_scalar_nonzero = False
        if isinstance(mu, Tensor):
            if mu.data.is_complex() or mu.data.dtype == torch.bool:
                raise TypeError(f"mu must be real numeric, got {mu.data.dtype}.")
            _check_supported_integer(mu.data, "mu")
            mu_rank = mu.rank()
            if mu_rank not in (0, len(batch_dims), len(batch_dims) + 1):
                raise ValueError(
                    f"spectral_filter: incompatible mu rank {mu_rank} for operator rank {target.rank()}."
                )
            dev = _common_torch_device(target, mu)
            mu_aligned = (
                mu
                if mu_rank == 0
                else _align_leading_axes(mu, batch_dims, "spectral_filter")
            )
            h_dev = h_raw if h_raw.device == dev else h_raw.to(device=dev)
            mu_dev_tensor = (
                mu_aligned.data
                if mu_aligned.data.device == dev
                else mu_aligned.data.to(device=dev)
            )
        else:
            mu_scalar = _validate_finite(mu, "mu")
            mu_scalar_nonzero = mu_scalar != 0.0
            h_dev = h_raw

        needs_grad = torch.is_grad_enabled() and (
            h_dev.requires_grad
            or (mu_dev_tensor is not None and mu_dev_tensor.requires_grad)
        )
        if needs_grad:
            out_data = cast(
                torch.Tensor,
                _HermitianSpectralFilterFn.apply(
                    h_dev,
                    mu_dev_tensor,
                    spec,
                    side,
                    mu_scalar,
                    mu_scalar_nonzero,
                    hermitize_output,
                ),
            )
        else:
            out_data, _, _, _ = _hermitian_spectral_filter_eval(
                h_dev,
                mu_dev_tensor,
                spec,
                side=side,
                mu_scalar=mu_scalar,
                mu_scalar_nonzero=mu_scalar_nonzero,
                hermitize_output=hermitize_output,
                compute_dd=False,
            )
        return Tensor(
            data=out_data, dims=cast(tuple[StateSpace[Any], ...], target.dims)
        )

    if not isinstance(eigensystem, tuple) or len(eigensystem) != 2:
        raise ValueError("eigensystem must be a 2-tuple (eigenvalues, eigenvectors).")
    evals_in, evecs_in = eigensystem
    if not isinstance(evals_in, Tensor) or not isinstance(evecs_in, Tensor):
        raise TypeError("eigensystem entries must be qten Tensor instances.")
    if evals_in.rank() != target.rank() - 1 or evecs_in.rank() != target.rank():
        raise ValueError(
            "eigensystem ranks do not match operator rank "
            f"{target.rank()}: {(evals_in.rank(), evecs_in.rank())}."
        )
    evals = _align_leading_axes(evals_in, batch_dims, "spectral_filter")
    evecs = _align_leading_axes(evecs_in, batch_dims, "spectral_filter")

    if not same_rays(evecs.dims[-2], row_dim):
        raise ValueError(
            "spectral_filter: eigenvector row axis does not span operator Hilbert space."
        )
    if evecs.dims[-2] is not row_dim and evecs.dims[-2] != row_dim:
        evecs = evecs.align(-2, row_dim)

    spec_evals = evals.dims[-1]
    spec_evecs = evecs.dims[-1]
    if spec_evecs is not spec_evals and not _batch_axis_matches(spec_evals, spec_evecs):
        if same_rays(spec_evecs, spec_evals):
            evecs = evecs.align(-1, spec_evals)
        else:
            raise ValueError(
                "spectral_filter: eigenvalue and eigenvector spectrum axes do not match."
            )

    n_orb = int(target.data.shape[-1])
    n_eig = int(evals.data.shape[-1])
    if not allow_partial and n_eig != n_orb:
        raise ValueError(
            f"spectral_filter: eigensystem spectrum dimension ({n_eig}) must match "
            f"operator dimension ({n_orb}) unless allow_partial=True."
        )
    if allow_partial and n_eig > n_orb:
        raise ValueError(
            f"spectral_filter: partial eigensystem dimension ({n_eig}) cannot exceed "
            f"operator dimension ({n_orb})."
        )

    weights = spectral_weights(evals, spec, side=side, mu=mu)
    dev = _common_torch_device(weights, evecs)
    common_dtype = torch.promote_types(evecs.data.dtype, weights.data.dtype)
    w_data = weights.data.to(device=dev, dtype=common_dtype)
    v_data = (
        evecs.data
        if (evecs.data.device == dev and evecs.data.dtype == common_dtype)
        else evecs.data.to(device=dev, dtype=common_dtype)
    )
    mat = torch.matmul(v_data * w_data.unsqueeze(-2), v_data.mH)
    out = Tensor(data=mat, dims=cast(tuple[StateSpace[Any], ...], target.dims))
    if hermitize_output:
        return hermitize(out)
    return out


__all__ = [
    "ErfcShiftFilter",
    "FilterSpec",
    "Gevrey2Filter",
    "OneSidedPowerFilter",
    "erfc_shift",
    "filter_spec",
    "gevrey2",
    "one_sided_gaussian",
    "one_sided_p4",
    "spectral_filter",
    "spectral_weights",
]
