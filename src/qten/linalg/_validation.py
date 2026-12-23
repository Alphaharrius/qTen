"""Shared input validation, finiteness checks, and Bloch-frame alignment utilities."""

from __future__ import annotations

from typing import Any

import torch

from .tensors import Tensor


def validate_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a positive integer (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}.")
    return int(value)


def validate_chunk_k(chunk_k: int | None) -> int | None:
    """Validate an optional positive momentum chunk size."""
    if chunk_k is None:
        return None
    return validate_positive_int(chunk_k, "chunk_k")


def require_finite_batch(
    data: torch.Tensor,
    label: str,
    *,
    chunk_k: int | None = None,
) -> None:
    """Raise ``ValueError`` if ``data`` contains any NaN or Inf entry (chunked along axis 0)."""
    if int(data.numel()) == 0:
        return
    if data.ndim == 0 or chunk_k is None:
        if not bool(torch.isfinite(data).all().item()):
            raise ValueError(f"{label} contains non-finite values.")
        return
    n_k = int(data.shape[0])
    step = validate_positive_int(chunk_k, "chunk_k")
    for k0 in range(0, n_k, step):
        k1 = min(k0 + step, n_k)
        if not bool(torch.isfinite(data[k0:k1]).all().item()):
            raise ValueError(f"{label} contains non-finite values.")


def require_finite_tensor(
    tensor: Tensor[Any],
    label: str,
    *,
    chunk_k: int | None = None,
) -> None:
    """Raise ``ValueError`` if ``tensor.data`` contains any NaN or Inf entry."""
    require_finite_batch(tensor.data, label, chunk_k=chunk_k)


def scalar_residual(val: Tensor[Any] | float) -> float:
    """Extract a Python float from a scalar ``Tensor`` or float residual."""
    return float(val.data.item()) if isinstance(val, Tensor) else float(val)


def align_bloch_frame(
    frame: Tensor[Any],
    momentum_space: Any,
    orbital_space: Any,
    label: str,
) -> Tensor[Any]:
    """Validate rank-3 Bloch frame ``(k, orb, band)`` and align axes 0 and 1 symbolically."""
    if frame.rank() != 3:
        raise ValueError(
            f"{label} must be rank-3 (k, orb, band), got rank {frame.rank()}."
        )
    out = frame
    if out.dims[0] is not momentum_space and out.dims[0] != momentum_space:
        out = out.align(0, momentum_space)
    if out.dims[1] is not orbital_space and out.dims[1] != orbital_space:
        out = out.align(1, orbital_space)
    return out


__all__ = [
    "align_bloch_frame",
    "require_finite_batch",
    "require_finite_tensor",
    "scalar_residual",
    "validate_chunk_k",
    "validate_positive_int",
]
