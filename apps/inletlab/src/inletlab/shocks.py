"""External shock system, total-pressure recovery and geometric mass-flow ratio.

Public API
----------
``analyze(inlet, mach)`` -> :class:`ExternalFlow` (frozen) for one freestream Mach;
``sweep(inlet, machs)`` -> list of them; ``shock_on_lip_mach(inlet)`` -> design Mach;
``ramp_train(mach, angles)`` -> (recovery, shocks, final Mach) for a bare ramp train;
``mil_e_5008b_recovery(mach)`` -> reference recovery.

Model: attached oblique shocks (weak branch) from the compression surface, then a terminal
normal shock at the entry Mach. Cone: Taylor-Maccoll (surface Mach, uniform p0 behind the
conical shock). MFR is the geometric capture ratio A0/A_capture; M <= 1 is pitot-like with
MFR = 1 (subsonic capture is set by the engine, see matching). Shock-shock interaction and
cowl-lip shocks are neglected. Ref: NACA 1135; Seddon & Goldsmith, Intake Aerodynamics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from sonicrc.core.constants import GAMMA
from sonicrc.core.gasdynamics import (
    cone_max_half_angle,
    cone_shock_state,
    normal_shock,
    oblique_shock_beta,
    oblique_shock_max_deflection,
    oblique_shock_post_mach,
    taylor_maccoll,
    tm_rhs,
)

from inletlab.geometry import AxiSpike, InletGeometry, Pitot, Ramp2D

_TOL = 1e-6


@dataclass(frozen=True)
class ShockInfo:
    """One shock: kind ('oblique', 'conical', 'normal'), angle beta [rad] from the local flow
    (pi/2 for normal), flow turning delta [rad], Mach before/after [-], p0 ratio [-]."""

    kind: str
    beta: float
    delta: float
    mach_before: float
    mach_after: float
    p0_ratio: float


@dataclass(frozen=True)
class ExternalFlow:
    """External-compression result at one freestream Mach.

    recovery: p0_engine_face/p0_inf (external + terminal normal shock, no diffuser loss);
    mfr: A0/A_capture (<= 1); shocks: external shock train then the terminal normal shock
    (empty for subsonic); shock_on_lip: first shock within 1e-6 of the cowl lip;
    shock_on_lip_mach: freestream Mach at which it would sit exactly on the lip (nan if none);
    entry_mach: Mach just upstream of the terminal shock (surface/last-region value);
    throat_mach: Mach just downstream of it (= entry_mach if none); attached: False if any
    shock detached (then the train stops at a normal shock and mfr = 1).
    """

    mach: float
    recovery: float
    mfr: float
    shocks: tuple[ShockInfo, ...]
    shock_on_lip: bool
    shock_on_lip_mach: float
    entry_mach: float
    throat_mach: float
    attached: bool = True


def mil_e_5008b_recovery(mach: float) -> float:
    """MIL-E-5008B reference recovery: 1 for M <= 1, else 1 - 0.075 (M - 1)^1.35 [-]."""
    return 1.0 if mach <= 1.0 else 1.0 - 0.075 * (mach - 1.0) ** 1.35


def _normal(mach: float, gamma: float) -> ShockInfo:
    ns = normal_shock(mach, gamma)
    return ShockInfo("normal", 0.5 * math.pi, 0.0, mach, ns.mach2, ns.p02_p01)


def ramp_train(
    mach: float, angles: tuple[float, ...], gamma: float = GAMMA
) -> tuple[float, list[ShockInfo], float, bool]:
    """Oblique train for incremental turning ``angles`` [rad].

    Returns (p0 ratio, shocks, Mach after the last attached shock, all_attached).
    """
    m, p0 = mach, 1.0
    out: list[ShockInfo] = []
    for d in angles:
        if m <= 1.0 + 1e-9 or d > oblique_shock_max_deflection(m, gamma):
            return p0, out, m, False
        beta = oblique_shock_beta(m, d, True, gamma)
        m2 = oblique_shock_post_mach(m, d, beta, gamma)
        r = normal_shock(m * math.sin(beta), gamma).p02_p01
        out.append(ShockInfo("oblique", beta, d, m, m2, r))
        p0 *= r
        m = m2
    return p0, out, m, True


def _terminal(
    p0: float, m: float, shocks: list[ShockInfo], gamma: float
) -> tuple[float, tuple[ShockInfo, ...], float]:
    """Append the terminal normal shock (if M > 1); return (recovery, shocks, throat Mach)."""
    if m > 1.0:
        ns = _normal(m, gamma)
        return p0 * ns.p0_ratio, (*shocks, ns), ns.mach_after
    return p0, tuple(shocks), m


# ----------------------------------------------------------------------------- pitot
def _analyze_pitot(mach: float, gamma: float) -> ExternalFlow:
    if mach <= 1.0:
        return ExternalFlow(mach, 1.0, 1.0, (), False, math.nan, mach, mach)
    ns = _normal(mach, gamma)
    return ExternalFlow(mach, ns.p0_ratio, 1.0, (ns,), False, math.nan, mach, ns.mach_after)


# ----------------------------------------------------------------------------- cone
def _cone_capture_fraction(
    mach: float, beta: float, theta_c: float, theta_lip: float, p0: float, gamma: float
) -> float:
    """A0/(pi R^2): freestream tube area per pi R^2 captured inside ray ``theta_lip`` (TM)."""
    vr0, vt0, _, _ = cone_shock_state(mach, beta, gamma)
    sol = solve_ivp(
        tm_rhs, (beta, theta_c), np.array([vr0, vt0]), args=(gamma,), method="DOP853",
        rtol=1e-10, atol=1e-12, dense_output=True,
    )

    def integrand(th: float) -> float:
        vr, vt = sol.sol(th)
        a2 = 1.0 - 0.5 * (gamma - 1.0) * (vr * vr + vt * vt)
        return float(a2 ** (1.0 / (gamma - 1.0)) * vr * math.sin(th))

    integral = quad(integrand, theta_c, theta_lip, epsabs=1e-12, epsrel=1e-10)[0]
    a1sq = 1.0 / (1.0 + 0.5 * (gamma - 1.0) * mach**2)
    rho1v1 = a1sq ** (1.0 / (gamma - 1.0)) * mach * math.sqrt(a1sq)
    return 2.0 * p0 * integral / rho1v1


def _analyze_cone(inlet: AxiSpike, mach: float, gamma: float) -> ExternalFlow:
    sol_mach = shock_on_lip_mach(inlet, gamma)
    if mach <= 1.0:
        return ExternalFlow(mach, 1.0, 1.0, (), False, sol_mach, mach, mach)
    tc = inlet.cone_half_angle
    if tc >= cone_max_half_angle(mach, gamma):
        ns = _normal(mach, gamma)
        return ExternalFlow(mach, ns.p0_ratio, 1.0, (ns,), False, sol_mach, mach,
                            ns.mach_after, attached=False)
    flow = taylor_maccoll(mach, tc, gamma)
    beta = flow.shock_angle
    p0 = normal_shock(mach * math.sin(beta), gamma).p02_p01
    cone = ShockInfo("conical", beta, tc, mach, flow.surface_mach, p0)
    rec, shocks, throat = _terminal(p0, flow.surface_mach, [cone], gamma)
    lip = inlet.lip_ray_angle
    if lip >= beta:
        mfr = 1.0
    else:
        r_sq = inlet.cowl_lip_r**2 + inlet.tip_x**2
        a0 = math.pi * r_sq * _cone_capture_fraction(mach, beta, tc, lip, p0, gamma)
        mfr = min(1.0, a0 / inlet.capture_area)
    on_lip = abs(lip - beta) < _TOL
    return ExternalFlow(mach, rec, mfr, shocks, on_lip, sol_mach, flow.surface_mach, throat)


# ----------------------------------------------------------------------------- ramp
def _trace_up(
    p: np.ndarray, phi: float, corner: tuple[float, float], a: float
) -> np.ndarray:
    """Move upstream from ``p`` along flow direction ``phi`` to the shock through ``corner``
    with absolute angle ``a``."""
    cx, cy = corner
    t = ((p[1] - cy) * math.cos(a) - (p[0] - cx) * math.sin(a)) / math.sin(phi - a)
    return p - t * np.array([math.cos(phi), math.sin(phi)])


def _analyze_ramp(inlet: Ramp2D, mach: float, gamma: float) -> ExternalFlow:
    sol_mach = shock_on_lip_mach(inlet, gamma)
    if mach <= 1.0:
        return ExternalFlow(mach, 1.0, 1.0, (), False, sol_mach, mach, mach)
    _, train, m_last, ok = ramp_train(mach, inlet.ramp_angles, gamma)
    n = len(train)
    if n == 0:
        ns = _normal(mach, gamma)
        return ExternalFlow(mach, ns.p0_ratio, 1.0, (ns,), False, sol_mach, mach,
                            ns.mach_after, attached=False)
    corners = inlet.corners()
    phis = np.cumsum(inlet.ramp_angles)  # surface/flow angle behind shock k
    ang = [float(phis[k - 1] if k else 0.0) + train[k].beta for k in range(n)]
    h = inlet.cowl_h
    ys = [corners[k][1] + math.tan(ang[k]) * (0.0 - corners[k][0]) for k in range(n)]

    def y_free(p: np.ndarray, region: int) -> float:
        """Freestream height of the streamline through ``p`` lying in ``region``."""
        for k in range(region - 1, -1, -1):
            p = _trace_up(p, float(phis[k]), corners[k], ang[k])
        return float(p[1])

    m = 0
    while m < n and ys[m] >= h:
        m += 1
    y_lip = y_free(np.array([0.0, h]), m)
    # freestream tube edge on each shock (streamline crossing shock k at x = 0, region k side)
    yb = [y_free(np.array([0.0, ys[k]]), k) for k in range(n)] + [0.0]
    cum = np.cumprod([s.p0_ratio for s in train])
    machs = [mach] + [s.mach_after for s in train]
    num = 0.0
    for j in range(m, n + 1):  # regions below the lip; region j is behind j shocks
        lo = yb[j]
        hi = y_lip if j == m else yb[j - 1]
        w = max(hi - lo, 0.0)
        p0j = float(cum[j - 1]) if j else 1.0
        mj = machs[j]
        num += w * p0j * (normal_shock(mj, gamma).p02_p01 if mj > 1.0 else 1.0)
    recovery = num / y_lip
    mfr = min(1.0, y_lip / h)
    _, shocks, throat = _terminal(1.0, m_last, list(train), gamma)
    on_lip = abs(ys[0] - h) / h < _TOL
    return ExternalFlow(mach, recovery, mfr, shocks, on_lip, sol_mach, m_last, throat,
                        attached=ok)


# ----------------------------------------------------------------------------- api
@lru_cache(maxsize=256)
def shock_on_lip_mach(inlet: InletGeometry, gamma: float = GAMMA) -> float:
    """Freestream Mach [-] at which the first shock lands exactly on the cowl lip (nan if
    none: Pitot, or not attainable on the weak branch)."""
    if isinstance(inlet, Pitot):
        return math.nan
    if isinstance(inlet, Ramp2D):
        beta = math.atan2(inlet.cowl_h, -inlet.apex_x)
        d = inlet.ramp_angles[0]
        t = math.tan(d)
        den = 2.0 / math.tan(beta) * math.sin(beta) ** 2 - t * (gamma + math.cos(2 * beta))
        m2 = (2.0 / math.tan(beta) + 2.0 * t) / den if den > 0.0 else -1.0
        if m2 <= 1.0:
            return math.nan
        return math.sqrt(m2)
    target = inlet.lip_ray_angle

    def resid(m: float) -> float:
        if inlet.cone_half_angle >= cone_max_half_angle(m, gamma):
            return -1.0
        return taylor_maccoll(m, inlet.cone_half_angle, gamma).shock_angle - target

    # shock angle falls monotonically with Mach once the cone is attached
    m_min = float(
        brentq(lambda m: cone_max_half_angle(m, gamma) - inlet.cone_half_angle,
               1.0 + 1e-6, 50.0, xtol=1e-10)
    ) + 1e-6
    if resid(m_min) < 0.0 or resid(30.0) > 0.0:
        return math.nan
    return float(brentq(resid, m_min, 30.0, xtol=1e-10))


def analyze(inlet: InletGeometry, mach: float, gamma: float = GAMMA) -> ExternalFlow:
    """External flow of ``inlet`` at freestream Mach ``mach`` [-]."""
    if mach <= 0.0:
        raise ValueError("mach must be > 0")
    if isinstance(inlet, Pitot):
        return _analyze_pitot(mach, gamma)
    if isinstance(inlet, AxiSpike):
        return _analyze_cone(inlet, mach, gamma)
    return _analyze_ramp(inlet, mach, gamma)


def sweep(
    inlet: InletGeometry, machs: np.ndarray | list[float], gamma: float = GAMMA
) -> list[ExternalFlow]:
    """:func:`analyze` over an array of Mach numbers."""
    return [analyze(inlet, float(m), gamma) for m in machs]
