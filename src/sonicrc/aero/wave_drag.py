"""Supersonic area-rule wave drag (Harris far-field / von Karman slender-body, Eminton-Lord).

Derivation.  For an equivalent body of area distribution S(x), x in [0, L], the linearised
wave drag is (von Karman / Ashley-Landahl)
    D/q = -(1/2 pi) INT INT S''(a) S''(b) ln|a - b| da db,
with S taken as continuing from x = L as a cylinder (S' = 0 beyond; the base step is not
wave drag).  Put x = L/2 (1 - cos t) and use ln|cos t - cos u| = -ln 2 - sum (2/n) cos nt cos nu.
The measure S'' dx has zero total mass, so the constants drop out and
    D/q = (1/pi) sum_n c_n^2 / n,   c_n = INT cos(n t) dS'.
Integrating by parts (the boundary terms cancel exactly, including a non-zero S(L) and
S'(L)) gives c_n = n b_n with b_n = INT_0^pi S'(x(t)) sin(n t) dt, so
    D/q = (1/pi) sum_n n b_n^2,
    b_n = (2/L) [ S(L) U_n(L) - S(0) U_n(0) + INT_0^pi S(t) W_n(t) dt ],
with sin(n t)/sin t = sum_k cos(m_k t), m_k = n-1-2k, U_n(0) = n, U_n(L) = n(-1)^(n-1) and
W_n = sum_k m_k sin(m_k t) (smooth; no division by sin t).  Check: Sears-Haack S = Smax sin^3 t
gives only b_2 = 3 pi Smax/(2L), so D/q = 9 pi Smax^2/(2 L^2) = 128 V^2/(pi L^4).  Von Karman
ogive (S = S_b (t - sin(2t)/2)/pi, open base) gives b_1 = 2 S_b/L, D/q = 4 S_b^2/(pi L^2).
This is the Eminton-Lord Fourier-series result written in a form valid for S(L) != 0.

Harris/Mach-plane: D/q = average over roll angle theta of the slender-body drag of the
Mach-plane cut area distribution S_theta(x) (``geometry.area``).  The aircraft is symmetric
about y = 0, so theta need only span (-pi/2, pi/2).  Drag in newtons is ``d_over_q * q``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.area import (
    body_cut_area,
    flow_through_area,
    mach_beta,
    net_body_area,
    wings_cut_area,
)

FloatArray = NDArray[np.float64]

N_THETA_QUAD = 1024  # Gauss-Legendre nodes in the Glauert angle
RAMP_FRACTION = 0.01  # lead-in ramp length / body length for a non-zero S(0)
N_MODES = 120  # Fourier harmonics retained


@dataclass(frozen=True)
class WaveDragResult:
    """Harris wave drag: ``d_over_q`` (m^2), per-roll-angle values, grid, cut areas (m^2)."""

    d_over_q: float
    per_theta: FloatArray  # (n_theta,) D/q at each roll angle [m^2]
    x: FloatArray  # (n_x,) plane offsets [m]
    S_theta: FloatArray  # (n_theta, n_x) Mach-plane cut areas [m^2]
    theta: FloatArray  # (n_theta,) roll angles [rad]


def wave_drag_area(x: ArrayLike, S: ArrayLike, n_modes: int = N_MODES) -> float:
    """Slender-body wave drag D/q (m^2) of area distribution S (m^2) at stations x (m).

    S(x[0]) should be 0 (a non-zero value is handled); S(x[-1]) may be non-zero (base):
    the body is then continued aft as a cylinder.  A non-zero S(x[0]) is ramped in over the
    1% of length ahead of x[0] (smoothstep), since a sudden jump has unbounded linear drag.
    """
    xa = np.asarray(x, dtype=float)
    sa = np.asarray(S, dtype=float)
    if xa.ndim != 1 or xa.shape != sa.shape or xa.size < 4 or np.any(np.diff(xa) <= 0):
        raise ValueError("x must be strictly increasing 1-D, S the same shape, >= 4 points")
    if abs(sa[0]) > 1e-9 * max(float(np.max(np.abs(sa))), 1e-30):
        # Leading step (e.g. an open inlet lip): a true jump has infinite linear-theory drag,
        # so ramp it smoothly (smoothstep) from 0 over RAMP_FRACTION of the length.
        w = RAMP_FRACTION * (xa[-1] - xa[0])
        u = np.linspace(0.0, 1.0, 17)[:-1]
        xa = np.concatenate([xa[0] - w * (1.0 - u), xa])
        sa = np.concatenate([sa[0] * (3.0 * u**2 - 2.0 * u**3), sa])
    length = xa[-1] - xa[0]
    g, gw = np.polynomial.legendre.leggauss(N_THETA_QUAD)  # Gauss-Legendre in t (no end error)
    t = 0.5 * np.pi * (g + 1.0)
    xt = xa[0] + 0.5 * length * (1.0 - np.cos(t))
    sw = CubicSpline(xa, sa)(xt) * gw * 0.5 * np.pi
    total = 0.0
    w_prev2 = np.zeros_like(t)  # W_{n-2}
    w_prev1 = np.zeros_like(t)  # W_{n-1}  (W_0 = W_1 = 0)
    for n in range(1, n_modes + 1):
        if n == 1:
            w_n = np.zeros_like(t)
        else:
            w_n = w_prev2 + 2.0 * (n - 1) * np.sin((n - 1) * t)
        u_end = n * (-1.0) ** (n - 1)
        b = (2.0 / length) * (sa[-1] * u_end - sa[0] * n + float(np.dot(sw, w_n)))
        total += n * b * b
        w_prev2, w_prev1 = w_prev1, w_n
    return float(total / np.pi)


def sears_haack_area(length: float, volume: float, x: ArrayLike) -> FloatArray:
    """Sears-Haack area distribution (m^2) at ``x`` (m): 16V/(3 pi L) (4 xi (1-xi))^1.5."""
    xi = np.clip(np.asarray(x, dtype=float) / length, 0.0, 1.0)
    s = 16.0 * volume / (3.0 * np.pi * length) * (4.0 * xi * (1.0 - xi)) ** 1.5
    return np.asarray(s, dtype=float)


def sears_haack_drag(length: float, volume: float) -> float:
    """Minimum slender-body wave drag D/q = 128 V^2 / (pi L^4) (m^2), V in m^3, L in m."""
    return 128.0 * volume**2 / (np.pi * length**4)


@dataclass(frozen=True)
class SearsHaackFloor:
    """Equivalent Sears-Haack comparison: length (m), volume (m^3), D/q (m^2)."""

    length: float
    volume: float
    d_over_q: float


def _x_end(aircraft: Aircraft) -> float:
    """Aftmost x (m) of body or any surface trailing edge."""
    xe = aircraft.body.length
    for w in aircraft.wings:
        for s in (0.0, w.semi_span):
            y = s if w.vertical else w.y_root + s
            xe = max(xe, float(w.x_te(y)))
    return xe


def _r_extent(aircraft: Aircraft) -> float:
    """Largest distance (m) of any geometry from the x-axis."""
    r = aircraft.body.max_radius()
    for w in aircraft.wings:
        far = (
            np.hypot(w.y_root, w.z + w.semi_span)
            if w.vertical
            else np.hypot(w.y_root + w.semi_span, w.z)
        )
        r = max(r, float(far))
    return r


def equivalent_sears_haack(aircraft: Aircraft, n: int = 2001) -> SearsHaackFloor:
    """Sears-Haack floor for the aircraft: same length and net external volume (M=1 slices)."""
    length = aircraft.body.length
    x = np.linspace(0.0, length, n)
    s = body_cut_area(aircraft.body, x, 1.0) - flow_through_area(aircraft, x)
    s = np.maximum(s, 0.0) + wings_cut_area(aircraft, x, 1.0, 0.0)
    vol = float(np.trapezoid(s, x))
    return SearsHaackFloor(length, vol, sears_haack_drag(length, vol))


def harris_wave_drag(
    aircraft: Aircraft, mach: float, n_theta: int = 16, n_x: int = 201
) -> WaveDragResult:
    """Wave drag D/q (m^2): slender-body drag averaged over ``n_theta`` Mach-plane roll angles.

    ``mach`` <= 1 gives normal slicing (M = 1 limit).  Drag N = d_over_q * q.
    """
    beta = mach_beta(mach)
    reach = beta * _r_extent(aircraft)
    x = np.linspace(-reach, _x_end(aircraft) + reach, n_x)
    # the stream tube is tilted like the body (see geometry.area), so the lip stays an annulus
    if beta == 0.0:
        theta = np.zeros(1)
    else:
        theta = (np.arange(n_theta) + 0.5) * np.pi / n_theta - 0.5 * np.pi
    body_net = net_body_area(aircraft, x, mach)
    s_theta = np.array([body_net + wings_cut_area(aircraft, x, mach, float(th)) for th in theta])
    per = np.array([wave_drag_area(x, s) for s in s_theta])
    if beta == 0.0:  # all roll angles identical
        per = np.full(n_theta, per[0])
        s_theta = np.repeat(s_theta, n_theta, axis=0)
        theta = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_theta, endpoint=False)
    return WaveDragResult(float(np.mean(per)), per, x, s_theta, theta)
