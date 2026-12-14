"""Symmetric thickness laws for wing and fin sections.

All laws are returned *normalised*: ``thickness(xc)`` is the local thickness-to-chord ratio
divided by the maximum thickness-to-chord ratio, so the maximum value is exactly 1 and the
physical thickness is ``thickness(xc) * t_c * chord`` (metres).  ``xc`` is x/c in [0, 1];
values outside return 0.  Pure functions, numpy in/out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar

FloatArray = NDArray[np.float64]


def _naca_raw(xc: FloatArray) -> FloatArray:
    """Unnormalised NACA 00xx half-thickness shape (closed trailing edge, t/c = 0.2 form / 5)."""
    x = np.clip(xc, 0.0, 1.0)
    return 0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4


_res = minimize_scalar(
    lambda x: -float(_naca_raw(np.asarray(x))),
    bounds=(0.1, 0.6),
    method="bounded",
    options={"xatol": 1e-12},
)
_NACA_XMAX = float(_res.x)
_NACA_NORM = float(_naca_raw(np.asarray(_NACA_XMAX)))


def biconvex(xc: ArrayLike) -> FloatArray:
    """Normalised biconvex (parabolic-arc) thickness 4x(1-x); max 1 at x/c=0.5 (dimensionless)."""
    x = np.asarray(xc, dtype=float)
    return np.where((x >= 0) & (x <= 1), 4.0 * x * (1.0 - x), 0.0)


def diamond(xc: ArrayLike) -> FloatArray:
    """Normalised double-wedge (diamond) thickness; max 1 at x/c=0.5 (dimensionless)."""
    x = np.asarray(xc, dtype=float)
    return np.where((x >= 0) & (x <= 1), 1.0 - np.abs(2.0 * x - 1.0), 0.0)


def naca4_sym(xc: ArrayLike) -> FloatArray:
    """Normalised NACA 4-digit symmetric (closed TE) thickness; max 1 near x/c=0.30."""
    x = np.asarray(xc, dtype=float)
    return np.where((x >= 0) & (x <= 1), _naca_raw(x) / _NACA_NORM, 0.0)


_LAWS = {"biconvex": biconvex, "diamond": diamond, "naca4_sym": naca4_sym}
_XMAX = {"biconvex": 0.5, "diamond": 0.5, "naca4_sym": _NACA_XMAX}
# Cross-section area / (chord * t_max): integral of the normalised thickness over x/c.
_AREA = {"biconvex": 2.0 / 3.0, "diamond": 0.5}


@dataclass(frozen=True)
class Airfoil:
    """A named symmetric thickness law (``biconvex``, ``diamond`` or ``naca4_sym``)."""

    name: str = "biconvex"

    def __post_init__(self) -> None:
        if self.name not in _LAWS:
            raise ValueError(f"unknown airfoil {self.name!r}; choose from {sorted(_LAWS)}")

    def thickness(self, xc: ArrayLike) -> FloatArray:
        """Normalised thickness (max = 1) at chord fraction ``xc`` (dimensionless)."""
        return np.asarray(_LAWS[self.name](xc), dtype=float)

    @property
    def max_thickness_location(self) -> float:
        """Chord fraction x/c of maximum thickness (dimensionless)."""
        return _XMAX[self.name]

    @property
    def area_factor(self) -> float:
        """Section area divided by chord * max thickness (dimensionless)."""
        if self.name in _AREA:
            return _AREA[self.name]
        x = np.linspace(0.0, 1.0, 20001)
        return float(np.trapezoid(self.thickness(x), x))


BICONVEX = Airfoil("biconvex")
DIAMOND = Airfoil("diamond")
NACA4_SYM = Airfoil("naca4_sym")
