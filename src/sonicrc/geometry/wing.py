"""Trapezoidal wing / fin planform with a symmetric thickness law.

A ``Wing`` with ``vertical=False`` is a horizontal surface mirrored about y=0 (both halves);
with ``vertical=True`` it is a single fin extending upward (+z) from the root.

Span coordinate ``y`` used by the methods:
  * horizontal: absolute lateral station (m); symmetric, root at ``|y| = y_root``.
  * vertical: height above the fin root (m), 0 at the root, ``semi_span`` at the tip.
``semi_span`` is always measured from the root station.  Chord/thickness are 0 outside the
planform.  The planform is *not* clipped by the body unless ``exposed_*`` is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sonicrc.geometry.airfoil import BICONVEX, Airfoil
from sonicrc.geometry.body import Body

FloatArray = NDArray[np.float64]

# Wetted/exposed area ratio ~ 2.02 (two surfaces + thickness) times (1 + 0.2 t/c): the usual
# Raymer-style estimate for thin surfaces, applied with the span-mean t/c.
WETTED_FACTOR = 2.02
WETTED_TC_COEFF = 0.2


@dataclass(frozen=True)
class Wing:
    """Trapezoidal lifting/control surface. Lengths in m, sweep in degrees (leading edge)."""

    x_apex: float
    y_root: float
    z: float
    root_chord: float
    tip_chord: float
    semi_span: float
    le_sweep_deg: float
    t_c_root: float
    t_c_tip: float
    airfoil: Airfoil = field(default=BICONVEX)
    vertical: bool = False
    name: str = "wing"

    def __post_init__(self) -> None:
        if self.root_chord <= 0 or self.tip_chord < 0 or self.semi_span <= 0:
            raise ValueError("need root_chord > 0, tip_chord >= 0, semi_span > 0")

    # -- planform -----------------------------------------------------------------------
    def _s(self, y: ArrayLike) -> FloatArray:
        """Span fraction coordinate (m from root) for station ``y``."""
        ya = np.asarray(y, dtype=float)
        return ya if self.vertical else np.abs(ya) - self.y_root

    def chord(self, y: ArrayLike) -> FloatArray:
        """Local chord (m) at span station ``y`` (m); 0 outside the span."""
        s = self._s(y)
        c = self.root_chord + (self.tip_chord - self.root_chord) * s / self.semi_span
        return np.where((s >= 0) & (s <= self.semi_span), c, 0.0)

    def x_le(self, y: ArrayLike) -> FloatArray:
        """Leading-edge x (m) at span station ``y`` (m); linearly extrapolated outside."""
        return self.x_apex + self._s(y) * np.tan(np.radians(self.le_sweep_deg))

    def t_c(self, y: ArrayLike) -> FloatArray:
        """Local thickness-to-chord ratio at span station ``y`` (dimensionless)."""
        f = np.clip(self._s(y) / self.semi_span, 0.0, 1.0)
        return self.t_c_root + (self.t_c_tip - self.t_c_root) * f

    def thickness(self, x: ArrayLike, y: ArrayLike) -> FloatArray:
        """Physical section thickness (m) at (x, y); 0 outside the planform."""
        c = self.chord(y)
        safe = np.where(c > 0, c, 1.0)
        xc = (np.asarray(x, dtype=float) - self.x_le(y)) / safe
        t = self.airfoil.thickness(xc) * self.t_c(y) * c
        return np.where(c > 0, t, 0.0)

    def planform_area(self) -> float:
        """Total planform area (m^2), both halves unless vertical."""
        a = 0.5 * (self.root_chord + self.tip_chord) * self.semi_span
        return float(a if self.vertical else 2.0 * a)

    def mac(self) -> float:
        """Mean aerodynamic chord (m) of the trapezoidal planform."""
        cr, ct = self.root_chord, self.tip_chord
        return float(2.0 / 3.0 * (cr * cr + cr * ct + ct * ct) / (cr + ct))

    def y_mac(self) -> float:
        """Span distance from the root (m) of the MAC."""
        cr, ct = self.root_chord, self.tip_chord
        return float(self.semi_span * (cr + 2.0 * ct) / (3.0 * (cr + ct)))

    def x_mac_le(self) -> float:
        """x of the leading edge of the MAC (m)."""
        return float(self.x_apex + self.y_mac() * np.tan(np.radians(self.le_sweep_deg)))

    def x_te(self, y: ArrayLike) -> FloatArray:
        """Trailing-edge x (m) at span station ``y`` (m)."""
        return self.x_le(y) + self.chord(y)

    def volume(self) -> float:
        """Total material volume (m^3) of the surface, including the part inside the body."""
        # chord^2 * t/c is cubic in span -> 3-point Gauss-Legendre is exact.
        g, w = np.polynomial.legendre.leggauss(3)
        s = 0.5 * self.semi_span * (g + 1.0)
        c = self.root_chord + (self.tip_chord - self.root_chord) * s / self.semi_span
        tc = self.t_c_root + (self.t_c_tip - self.t_c_root) * s / self.semi_span
        v = 0.5 * self.semi_span * float(np.sum(w * c * c * tc)) * self.airfoil.area_factor
        return v if self.vertical else 2.0 * v

    # -- body interaction ---------------------------------------------------------------
    def exposed_area(self, body: Body, n: int = 400) -> float:
        """Planform area (m^2) outside the body (midpoint rule, ``n`` x ``n`` cells)."""
        s = (np.arange(n) + 0.5) * self.semi_span / n
        ds = self.semi_span / n
        cr, ct = self.root_chord, self.tip_chord
        c = cr + (ct - cr) * s / self.semi_span
        le = self.x_apex + s * np.tan(np.radians(self.le_sweep_deg))
        f = (np.arange(n) + 0.5) / n
        x = le[:, None] + c[:, None] * f[None, :]
        if self.vertical:
            dist = np.hypot(self.y_root, self.z + s)[:, None]
        else:
            dist = np.hypot(self.y_root + s, self.z)[:, None]
        outside = dist > body.radius(x)
        area = float(np.sum(outside * (c * ds)[:, None]) / n)
        return area if self.vertical else 2.0 * area

    def wetted_area(self, body: Body) -> float:
        """Wetted area (m^2) ~ 2.02 * exposed * (1 + 0.2 * mean t/c) (thin-surface estimate)."""
        tc_mean = 0.5 * (self.t_c_root + self.t_c_tip)
        return WETTED_FACTOR * self.exposed_area(body) * (1.0 + WETTED_TC_COEFF * tc_mean)
