"""Pure spin-1/2 irrep label and coercions (zero dependency on pointgroups)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import sympy as sy

from ..abstracts import Operable

_HALF = sy.Rational(1, 2)
_SPIN_MS = (_HALF, -_HALF)


@dataclass(frozen=True)
class Spin(Operable):
    r"""
    Spin-1/2 projection label \(m_s = \pm 1/2\).

    Use as a typed irrep inside [`U1Basis`][qten.symbolics.hilbert_space.U1Basis]:

    ```python
    psi = U1Basis.new(site, Spin.up)
    ```

    Attributes
    ----------
    ms : sy.Rational
        Magnetic quantum number. Must be `+1/2` or `-1/2`.
    """

    ms: sy.Rational
    up: ClassVar[Spin]
    down: ClassVar[Spin]

    def __post_init__(self) -> None:
        ms = sy.Rational(self.ms)
        if ms not in _SPIN_MS:
            raise ValueError(f"Spin.ms must be ±1/2, got {self.ms}")
        object.__setattr__(self, "ms", ms)

    @property
    def is_up(self) -> bool:
        return self.ms == _HALF

    @property
    def is_down(self) -> bool:
        return self.ms == -_HALF

    def __str__(self) -> str:
        return "up" if self.is_up else "down"

    def __repr__(self) -> str:
        return f"Spin.{'up' if self.is_up else 'down'}"


Spin.up = Spin(_HALF)
Spin.down = Spin(-_HALF)


# mypy does not model multimethod's dynamic .register API.
@Operable.__lt__.register  # type: ignore[attr-defined]
def _(a: Spin, b: Spin) -> bool:
    return a.ms > b.ms  # up (+1/2) before down (-1/2)


@Operable.__gt__.register  # type: ignore[attr-defined]
def _(a: Spin, b: Spin) -> bool:
    return a.ms < b.ms


def as_spin(rep: object) -> Spin | None:
    """Return a Spin label, or None if `rep` is not a spin-1/2 irrep.

    Accepts [`Spin`][qten.phys.spin.Spin] and the leftover strings ``"up"`` /
    ``"down"`` so old bases still count as spinful instead of silently
    selecting ordinary projectors. The string ``"spin-up"`` is not a spin
    label.
    """
    if type(rep) is Spin:
        return rep
    if type(rep) is str and rep in {"up", "down"}:
        return Spin.up if rep == "up" else Spin.down
    return None


__all__ = ["Spin", "_HALF", "_SPIN_MS", "as_spin"]
