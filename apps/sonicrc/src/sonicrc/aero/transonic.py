"""Transonic wave-drag rise: Korn drag divergence, Lock/Raymer fairing, Harris supersonic tie-in.

Units: Mach dimensionless; wave drag as drag area D/q [m^2] (multiply by q for newtons).

Model for ``D_w/q`` versus Mach:
* M <= Mcr: zero. Mcr = M_DD - (0.1/80)^(1/3) (Korn/Mason; Raymer Sec. 12.5).
* Mcr < M <= M_PEAK (1.05): Lock-type quartic rise ``D_peak * ((M-Mcr)/(M_PEAK-Mcr))^4`` (the
  quartic exponent follows Lock's 20 (M-Mcr)^4; amplitude is fixed by the tie below).
* M >= M_PEAK: Harris Mach-plane wave drag (``harris_wave_drag``) at a few anchor Mach numbers,
  PCHIP-interpolated. Harris is evaluated once per anchor (~0.7 s each) and stored in an
  immutable ``WaveDragCurve``; interpolation is then free.
The whole curve is one monotone cubic Hermite (PCHIP) spline through these knots, so it is C1
and has its peak at M ~ 1.05 by construction. Slender-body theory itself peaks at M = 1 (and
overpredicts there); the quartic fairing replaces that last 5 % of Mach as a documented choice.

M_DD (Korn): M_DD = kappa/cos(L) - (t/c)/cos^2(L) - C_L/(10 cos^3 L), with kappa = 0.87 for
conventional (non-supercritical) sections. For this aircraft the swept wing alone would give
M_DD > 1, so the aircraft M_DD is the minimum over the wing (swept, C_L-loaded) and the unswept
body (t/c = 1/fineness, C_L = 0): the straight body governs the drag rise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator

from sonicrc.aero.wave_drag import harris_wave_drag
from sonicrc.geometry.aircraft import Aircraft

FloatArray = NDArray[np.float64]

KORN_KAPPA: float = 0.87  # technology factor, conventional sections
M_PEAK: float = 1.05  # Mach at which the fairing meets the Harris curve
HARRIS_ANCHORS: tuple[float, ...] = (1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0)
N_FAIRING_KNOTS: int = 8


def korn_mdd(cl: float, t_c: float, sweep_deg: float, kappa: float = KORN_KAPPA) -> float:
    """Korn drag-divergence Mach for lift coefficient ``cl``, thickness ``t_c``, sweep [deg]."""
    cs = math.cos(math.radians(sweep_deg))
    if cs <= 0.0:
        raise ValueError("sweep must be below 90 deg")
    return kappa / cs - t_c / cs**2 - cl / (10.0 * cs**3)


def critical_mach_from_mdd(mdd: float) -> float:
    """Critical Mach Mcr = M_DD - (0.1/80)^(1/3) (Korn/Mason relation as used by Raymer)."""
    return mdd - (0.1 / 80.0) ** (1.0 / 3.0)


def lock_wave_cd(mach: float, mcr: float) -> float:
    """Lock transonic wave-drag coefficient 20 (M - Mcr)^4 [-] (zero below Mcr)."""
    return 20.0 * max(mach - mcr, 0.0) ** 4


def aircraft_mdd(aircraft: Aircraft, cl: float = 0.0, kappa: float = KORN_KAPPA) -> float:
    """Aircraft drag-divergence Mach: min of lifting-wing Korn values and the body's."""
    values = [korn_mdd(0.0, 1.0 / aircraft.body.fineness(), 0.0, kappa)]
    for w in aircraft.wings:
        if w.vertical:
            continue
        tan_q = math.tan(math.radians(w.le_sweep_deg)) - 0.25 * (w.root_chord - w.tip_chord) / (
            w.semi_span
        )
        sweep_c4 = math.degrees(math.atan(tan_q))
        values.append(korn_mdd(cl, 0.5 * (w.t_c_root + w.t_c_tip), sweep_c4, kappa))
    return min(values)


@dataclass(frozen=True)
class WaveDragCurve:
    """Harris wave-drag anchors D/q [m^2] at supersonic Mach numbers (immutable cache)."""

    machs: tuple[float, ...]
    d_over_q_anchor: tuple[float, ...]

    def d_over_q(self, mach: ArrayLike, mdd: float) -> FloatArray:
        """Wave drag area D/q [m^2] at ``mach`` for drag-divergence Mach ``mdd``.

        Above the last anchor the value is held constant; the fairing needs M >= 1.05 anchors.
        """
        m = np.atleast_1d(np.asarray(mach, dtype=float))
        mcr = min(critical_mach_from_mdd(mdd), M_PEAK - 0.05)
        d_peak = self.d_over_q_anchor[0]
        fair = np.linspace(mcr, M_PEAK, N_FAIRING_KNOTS, endpoint=False)
        fair_d = d_peak * ((fair - mcr) / (M_PEAK - mcr)) ** 4
        knots = np.concatenate([fair, np.asarray(self.machs)])
        vals = np.concatenate([fair_d, np.asarray(self.d_over_q_anchor)])
        spline = PchipInterpolator(knots, vals, extrapolate=False)
        out = np.asarray(spline(np.clip(m, mcr, self.machs[-1])), dtype=float)
        return np.where(m <= mcr, 0.0, out)


def build_wave_curve(aircraft: Aircraft, mach_max: float = 1.05) -> WaveDragCurve:
    """Evaluate Harris wave drag at anchors up to the first one >= ``mach_max`` (~0.7 s each)."""
    machs: list[float] = []
    for a in HARRIS_ANCHORS:
        machs.append(a)
        if a >= mach_max:
            break
    d = [harris_wave_drag(aircraft, a).d_over_q for a in machs]
    return WaveDragCurve(tuple(machs), tuple(d))


def wave_drag_vs_mach(
    aircraft: Aircraft,
    machs: Sequence[float] | FloatArray,
    cl: float = 0.0,
    curve: WaveDragCurve | None = None,
) -> FloatArray:
    """Wave drag area D/q [m^2] over ``machs`` (multiply by q for N); Harris is cached in ``curve``.

    Pass a prebuilt ``curve`` (from ``build_wave_curve``) to avoid re-running Harris.
    """
    m = np.asarray(machs, dtype=float)
    if curve is None:
        curve = build_wave_curve(aircraft, float(np.max(m)))
    return curve.d_over_q(m, aircraft_mdd(aircraft, cl))
