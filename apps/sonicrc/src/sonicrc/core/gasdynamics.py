"""Compressible gas dynamics relations for a calorically perfect gas (SI, angles in rad).

All functions take ``gamma`` as a keyword with default ``GAMMA`` (air, 1.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from sonicrc.core.constants import GAMMA

ArrayF = NDArray[np.float64]


# --------------------------------------------------------------------------- isentropic
def isentropic_t_ratio(mach: ArrayLike, gamma: float = GAMMA) -> ArrayF:
    """Static-to-total temperature ratio T/T0 [-] for Mach number [-]."""
    m = np.asarray(mach, dtype=np.float64)
    return 1.0 / (1.0 + 0.5 * (gamma - 1.0) * m**2)


def isentropic_p_ratio(mach: ArrayLike, gamma: float = GAMMA) -> ArrayF:
    """Static-to-total pressure ratio p/p0 [-] for Mach number [-]."""
    return isentropic_t_ratio(mach, gamma) ** (gamma / (gamma - 1.0))


def isentropic_rho_ratio(mach: ArrayLike, gamma: float = GAMMA) -> ArrayF:
    """Static-to-total density ratio rho/rho0 [-] for Mach number [-]."""
    return isentropic_t_ratio(mach, gamma) ** (1.0 / (gamma - 1.0))


def area_ratio(mach: ArrayLike, gamma: float = GAMMA) -> ArrayF:
    """Area ratio A/A* [-] for Mach number [-] (quasi-1D isentropic nozzle)."""
    m = np.asarray(mach, dtype=np.float64)
    gp1 = gamma + 1.0
    base = (2.0 / gp1) * (1.0 + 0.5 * (gamma - 1.0) * m**2)
    return (1.0 / m) * base ** (gp1 / (2.0 * (gamma - 1.0)))


def mach_from_area_ratio(ar: float, supersonic: bool, gamma: float = GAMMA) -> float:
    """Mach number [-] giving area ratio A/A* = ``ar`` on the requested branch."""
    if ar < 1.0:
        raise ValueError(f"area ratio must be >= 1, got {ar}")
    if ar == 1.0:
        return 1.0

    def resid(m: float) -> float:
        return float(area_ratio(m, gamma)) - ar

    if supersonic:
        hi = 2.0
        while resid(hi) < 0.0:
            hi *= 2.0
        return float(brentq(resid, 1.0, hi, xtol=1e-14, rtol=1e-14))
    lo = 1e-6
    if resid(lo) < 0.0:
        raise ValueError(f"area ratio {ar} unreachable on subsonic branch")
    return float(brentq(resid, lo, 1.0, xtol=1e-14, rtol=1e-14))


# --------------------------------------------------------------------------- normal shock
@dataclass(frozen=True)
class NormalShock:
    """Downstream state across a normal shock (ratios are post/pre unless noted)."""

    mach1: float
    mach2: float
    p2_p1: float
    t2_t1: float
    rho2_rho1: float
    p02_p01: float


def normal_shock(mach1: float, gamma: float = GAMMA) -> NormalShock:
    """Normal shock relations [-] for upstream Mach ``mach1`` >= 1."""
    if mach1 < 1.0:
        raise ValueError(f"normal shock requires M1 >= 1, got {mach1}")
    m2sq = mach1**2
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    mach2_sq = (1.0 + 0.5 * gm1 * m2sq) / (gamma * m2sq - 0.5 * gm1)
    p2_p1 = 1.0 + 2.0 * gamma / gp1 * (m2sq - 1.0)
    rho2_rho1 = gp1 * m2sq / (gm1 * m2sq + 2.0)
    t2_t1 = p2_p1 / rho2_rho1
    p02_p01 = (rho2_rho1) ** (gamma / gm1) * (gp1 / (2.0 * gamma * m2sq - gm1)) ** (1.0 / gm1)
    return NormalShock(
        mach1=mach1,
        mach2=math.sqrt(mach2_sq),
        p2_p1=p2_p1,
        t2_t1=t2_t1,
        rho2_rho1=rho2_rho1,
        p02_p01=p02_p01,
    )


# --------------------------------------------------------------------------- oblique shock
def _theta_from_beta(mach1: float, beta: float, gamma: float) -> float:
    """Flow deflection [rad] behind an oblique shock of angle ``beta`` (theta-beta-M)."""
    s2 = math.sin(beta) ** 2
    num = 2.0 / math.tan(beta) * (mach1**2 * s2 - 1.0)
    den = mach1**2 * (gamma + math.cos(2.0 * beta)) + 2.0
    return math.atan(num / den)


def _max_deflection_point(mach1: float, gamma: float) -> tuple[float, float]:
    """Return (beta at max deflection, max deflection) [rad] for upstream Mach ``mach1``."""
    mu = math.asin(1.0 / mach1)
    res = minimize_scalar(
        lambda b: -_theta_from_beta(mach1, b, gamma),
        bounds=(mu, 0.5 * math.pi),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(res.x), float(-res.fun)


def oblique_shock_max_deflection(mach1: float, gamma: float = GAMMA) -> float:
    """Maximum attached-shock flow deflection [rad] at upstream Mach ``mach1`` > 1."""
    if mach1 <= 1.0:
        raise ValueError(f"oblique shock requires M1 > 1, got {mach1}")
    return _max_deflection_point(mach1, gamma)[1]


def oblique_shock_beta(
    mach1: float, theta: float, weak: bool = True, gamma: float = GAMMA
) -> float:
    """Shock angle beta [rad] (from the upstream flow) for deflection ``theta`` [rad]."""
    if mach1 <= 1.0:
        raise ValueError(f"oblique shock requires M1 > 1, got {mach1}")
    if theta < 0.0:
        raise ValueError(f"deflection must be >= 0, got {theta}")
    mu = math.asin(1.0 / mach1)
    if theta == 0.0:
        return mu if weak else 0.5 * math.pi
    beta_m, theta_max = _max_deflection_point(mach1, gamma)
    if theta > theta_max:
        raise ValueError(
            f"deflection {math.degrees(theta):.3f} deg exceeds max "
            f"{math.degrees(theta_max):.3f} deg at M1={mach1}"
        )

    def resid(b: float) -> float:
        return _theta_from_beta(mach1, b, gamma) - theta

    if weak:
        return float(brentq(resid, mu, beta_m, xtol=1e-14, rtol=1e-14))
    return float(brentq(resid, beta_m, 0.5 * math.pi, xtol=1e-14, rtol=1e-14))


def oblique_shock_post_mach(mach1: float, theta: float, beta: float, gamma: float = GAMMA) -> float:
    """Downstream Mach number [-] behind an oblique shock (deflection theta, angle beta, rad)."""
    mn1_sq = (mach1 * math.sin(beta)) ** 2
    mn2_sq = (1.0 + 0.5 * (gamma - 1.0) * mn1_sq) / (gamma * mn1_sq - 0.5 * (gamma - 1.0))
    return math.sqrt(mn2_sq) / math.sin(beta - theta)


# --------------------------------------------------------------------------- Prandtl-Meyer
def prandtl_meyer_nu(mach: float, gamma: float = GAMMA) -> float:
    """Prandtl-Meyer function nu(M) [rad] for supersonic Mach ``mach`` >= 1."""
    if mach < 1.0:
        raise ValueError(f"Prandtl-Meyer requires M >= 1, got {mach}")
    k = math.sqrt((gamma + 1.0) / (gamma - 1.0))
    m2m1 = mach**2 - 1.0
    return k * math.atan(math.sqrt(m2m1 / k**2)) - math.atan(math.sqrt(m2m1))


def prandtl_meyer_mach(nu: float, gamma: float = GAMMA) -> float:
    """Inverse Prandtl-Meyer: Mach number [-] for expansion angle ``nu`` [rad]."""
    nu_max = 0.5 * math.pi * (math.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)
    if nu < 0.0 or nu >= nu_max:
        raise ValueError(f"nu must be in [0, {nu_max:.6f}) rad, got {nu}")
    if nu == 0.0:
        return 1.0
    hi = 2.0
    while prandtl_meyer_nu(hi, gamma) < nu:
        hi *= 2.0
    return float(brentq(lambda m: prandtl_meyer_nu(m, gamma) - nu, 1.0, hi, xtol=1e-14))


# --------------------------------------------------------------------------- Taylor-Maccoll
@dataclass(frozen=True)
class ConeFlow:
    """Inviscid supersonic flow over a sharp cone (velocities nondimensional by a0)."""

    shock_angle: float  # rad, from freestream
    surface_mach: float  # [-]
    surface_cp: float  # [-], referenced to freestream q
    surface_velocity: float  # nondimensional, by a0 (stagnation sound speed)


def tm_rhs(theta: float, y: ArrayF, gamma: float) -> list[float]:
    """Taylor-Maccoll ODE: y = [V_r, V_theta], velocities nondimensional by a0."""
    vr = float(y[0])
    vt = float(y[1])
    a2 = 1.0 - 0.5 * (gamma - 1.0) * (vr * vr + vt * vt)
    cot = math.cos(theta) / math.sin(theta)
    w = (-a2 * (2.0 * vr + cot * vt) + vr * vt * vt) / (a2 - vt * vt)
    return [vt, w]


def cone_shock_state(
    mach1: float, beta: float, gamma: float = GAMMA
) -> tuple[float, float, float, float]:
    """Post-shock (V_r, V_theta, a2^2, p2/p1) at theta = beta, nondim by a0.

    The flow behind the (conical) shock is deflected by the oblique-shock angle
    delta(beta), not by the cone half-angle; the cone enters only as the surface BC.
    """
    a1sq = 1.0 / (1.0 + 0.5 * (gamma - 1.0) * mach1**2)
    v1 = mach1 * math.sqrt(a1sq)
    mn1_sq = (mach1 * math.sin(beta)) ** 2
    vn1 = v1 * math.sin(beta)
    vt_tan = v1 * math.cos(beta)
    vn2 = vn1 * (2.0 + (gamma - 1.0) * mn1_sq) / ((gamma + 1.0) * mn1_sq)
    v2 = math.hypot(vt_tan, vn2)
    delta = _theta_from_beta(mach1, beta, gamma)
    vr = v2 * math.cos(beta - delta)
    vt = -v2 * math.sin(beta - delta)
    a2sq = 1.0 - 0.5 * (gamma - 1.0) * v2 * v2
    p2_p1 = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn1_sq - 1.0)
    return vr, vt, a2sq, p2_p1


_tm_rhs = tm_rhs  # backwards-compatible private aliases
_shock_state = cone_shock_state


def _vt_zero(theta: float, y: ArrayF, gamma: float) -> float:
    return float(y[1])


_vt_zero.terminal = True  # type: ignore[attr-defined]


def _cone_surface(mach1: float, beta: float, gamma: float) -> tuple[float, float, float]:
    """Integrate TM from the shock inward to V_theta = 0: (cone angle, V_r, a2^2 post-shock).

    Returns nan angle if V_theta never vanishes (shock angle too small/invalid).
    """
    vr0, vt0, a2sq, _ = cone_shock_state(mach1, beta, gamma)
    sol = solve_ivp(
        tm_rhs,
        (beta, 1e-3),
        np.array([vr0, vt0]),
        args=(gamma,),
        method="RK45",
        events=_vt_zero,
        rtol=1e-9,
        atol=1e-11,
    )
    if not sol.success or len(sol.t_events[0]) == 0:
        return math.nan, math.nan, a2sq
    return float(sol.t_events[0][0]), float(sol.y_events[0][0][0]), a2sq


@lru_cache(maxsize=256)
def _cone_peak(mach1: float, gamma: float) -> tuple[float, float]:
    """(shock angle, cone half-angle) [rad] at the maximum attached cone angle."""
    mu = math.asin(1.0 / mach1)

    def f(b: float) -> float:
        v = _cone_surface(mach1, b, gamma)[0]
        return -v if math.isfinite(v) else 0.0

    grid = np.linspace(mu + 1e-4, 0.5 * math.pi - 1e-3, 25)
    vals = [f(float(b)) for b in grid]
    k = int(np.argmin(vals))
    lo = float(grid[max(k - 1, 0)])
    hi = float(grid[min(k + 1, len(grid) - 1)])
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    return float(res.x), float(-res.fun)


def cone_max_half_angle(mach1: float, gamma: float = GAMMA) -> float:
    """Maximum cone half-angle [rad] with an attached conical shock at Mach ``mach1`` > 1.

    NACA 1135: ~12-13 deg at M1.2, ~17 deg at M1.3, ~40 deg at M2.
    """
    if mach1 <= 1.0:
        raise ValueError(f"cone shock requires M1 > 1, got {mach1}")
    return _cone_peak(float(mach1), float(gamma))[1]


def taylor_maccoll(mach1: float, cone_half_angle: float, gamma: float = GAMMA) -> ConeFlow:
    """Attached (weak-shock) conical flow: shock angle, surface Mach and Cp.

    Args:
        mach1: freestream Mach [-], > 1.
        cone_half_angle: cone half angle [rad], must be below ``cone_max_half_angle``.
    """
    if mach1 <= 1.0:
        raise ValueError(f"Taylor-Maccoll requires M1 > 1, got {mach1}")
    if cone_half_angle <= 0.0:
        raise ValueError(f"cone half angle must be > 0, got {cone_half_angle}")
    mu = math.asin(1.0 / mach1)
    beta_pk, theta_max = _cone_peak(float(mach1), float(gamma))
    if cone_half_angle >= theta_max:
        raise ValueError(
            f"cone half angle {math.degrees(cone_half_angle):.2f} deg exceeds max attached "
            f"{math.degrees(theta_max):.2f} deg at M1={mach1}"
        )

    def resid(beta: float) -> float:
        return _cone_surface(mach1, beta, gamma)[0] - cone_half_angle

    lo = mu * (1.0 + 1e-9)
    if not math.isfinite(resid(lo)):
        lo = mu + 1e-6
    root = float(brentq(resid, lo, beta_pk, xtol=1e-12, rtol=1e-12))

    _, vr_s, a2sq = _cone_surface(mach1, root, gamma)
    _, _, _, p2_p1 = cone_shock_state(mach1, root, gamma)
    a_s_sq = 1.0 - 0.5 * (gamma - 1.0) * vr_s * vr_s
    surface_mach = vr_s / math.sqrt(a_s_sq)
    # Isentropic expansion from post-shock state to the surface; p_inf = p2 / p2_p1.
    p_surf_over_p1 = p2_p1 * (a_s_sq / a2sq) ** (gamma / (gamma - 1.0))
    surface_cp = 2.0 / (gamma * mach1**2) * (p_surf_over_p1 - 1.0)
    return ConeFlow(
        shock_angle=root,
        surface_mach=surface_mach,
        surface_cp=surface_cp,
        surface_velocity=vr_s,
    )


# --------------------------------------------------------------------------- pitot
def pitot_recovery(mach: float, gamma: float = GAMMA) -> float:
    """Pitot total-pressure recovery p02/p01 [-]: 1 for M <= 1, else normal-shock value."""
    if mach <= 1.0:
        return 1.0
    return normal_shock(mach, gamma).p02_p01
