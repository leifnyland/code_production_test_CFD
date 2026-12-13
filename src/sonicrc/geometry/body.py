"""Axisymmetric fuselage definition.

Coordinates: x aft from the nose tip (x=0), SI units.  The radius profile is either a PCHIP
interpolant through (x/L, r) control points or an analytic profile (Sears-Haack, von Karman).
All query methods are vectorised; ``radius``/``area`` return 0 outside [0, length].
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator

FloatArray = NDArray[np.float64]
Profile = Callable[[FloatArray], FloatArray]

_N_QUAD = 4001  # cosine-spaced integration stations


def _quad_grid(length: float) -> FloatArray:
    """Cosine-spaced stations on [0, length] (clusters at both ends) in metres."""
    return 0.5 * length * (1.0 - np.cos(np.linspace(0.0, np.pi, _N_QUAD)))


@dataclass(frozen=True)
class Body:
    """Body of revolution: ``length`` (m), control points ``x_over_l`` and ``radius`` (m).

    If ``profile`` (a function of x/L returning radius in m) is given it overrides the PCHIP
    interpolation; the control points then only record a sampled copy.
    """

    length: float
    x_over_l: tuple[float, ...]
    radius_pts: tuple[float, ...]
    profile: Profile | None = field(default=None, repr=False, compare=False)
    _interp: PchipInterpolator = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        xs = np.asarray(self.x_over_l, dtype=float)
        rs = np.asarray(self.radius_pts, dtype=float)
        if self.length <= 0:
            raise ValueError("length must be positive")
        if xs.ndim != 1 or xs.size < 2 or xs.size != rs.size:
            raise ValueError("x_over_l and radius_pts must be equal-length 1-D, >= 2 points")
        if xs[0] != 0.0 or xs[-1] != 1.0 or np.any(np.diff(xs) <= 0):
            raise ValueError("x_over_l must increase strictly from 0 to 1")
        if np.any(rs < 0):
            raise ValueError("radii must be non-negative")
        object.__setattr__(self, "_interp", PchipInterpolator(xs, rs))

    # -- constructors -------------------------------------------------------------------
    @classmethod
    def sears_haack(
        cls,
        length: float,
        volume: float | None = None,
        r_max: float | None = None,
        n_points: int = 101,
    ) -> Body:
        """Sears-Haack body, ``length`` (m), from one of ``volume`` (m^3) or ``r_max`` (m)."""
        if (volume is None) == (r_max is None):
            raise ValueError("give exactly one of volume or r_max")
        if r_max is None:
            assert volume is not None
            r_max = float(np.sqrt(16.0 * volume / (3.0 * np.pi**2 * length)))
        rm = float(r_max)

        def prof(xi: FloatArray) -> FloatArray:
            return rm * np.clip(4.0 * xi * (1.0 - xi), 0.0, None) ** 0.75

        return cls._from_profile(length, prof, n_points)

    @classmethod
    def von_karman(cls, length: float, r_base: float, n_points: int = 101) -> Body:
        """Von Karman (LD-Haack, C=0) ogive of ``length`` and base radius ``r_base`` (m)."""
        rb = float(r_base)

        def prof(xi: FloatArray) -> FloatArray:
            th = np.arccos(1.0 - 2.0 * np.clip(xi, 0.0, 1.0))
            return rb * np.sqrt(np.clip(th - 0.5 * np.sin(2.0 * th), 0.0, None) / np.pi)

        return cls._from_profile(length, prof, n_points)

    @classmethod
    def _from_profile(cls, length: float, prof: Profile, n_points: int) -> Body:
        xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_points)))
        return cls(length, tuple(float(v) for v in xi), tuple(float(v) for v in prof(xi)), prof)

    # -- geometry queries ---------------------------------------------------------------
    def radius(self, x: ArrayLike) -> FloatArray:
        """Body radius (m) at axial station ``x`` (m); 0 outside the body."""
        xa = np.asarray(x, dtype=float)
        xi = xa / self.length
        inside = (xi >= 0.0) & (xi <= 1.0)
        xc = np.clip(xi, 0.0, 1.0)
        r = self.profile(xc) if self.profile is not None else self._interp(xc)
        return np.where(inside, r, 0.0)

    def area(self, x: ArrayLike) -> FloatArray:
        """Cross-sectional area (m^2) at axial station ``x`` (m)."""
        return np.pi * self.radius(x) ** 2

    def volume(self) -> float:
        """Enclosed volume (m^3)."""
        x = _quad_grid(self.length)
        return float(np.trapezoid(self.area(x), x))

    def wetted_area(self) -> float:
        """Lateral surface area (m^2), excluding any flat base cap."""
        x = _quad_grid(self.length)
        r = self.radius(x)
        drdx = np.gradient(r, x)
        return float(np.trapezoid(2.0 * np.pi * r * np.sqrt(1.0 + drdx**2), x))

    def max_radius(self) -> float:
        """Maximum radius (m)."""
        return float(np.max(self.radius(_quad_grid(self.length))))

    def fineness(self) -> float:
        """Fineness ratio length / max diameter (dimensionless)."""
        return self.length / (2.0 * self.max_radius())
