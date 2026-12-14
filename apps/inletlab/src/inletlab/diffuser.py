"""Subsonic diffuser A(x) from throat to engine face, loss model, terminal-shock position.

Geometry is a conical diffuser, x = 0 at the throat, x = L at the engine face. Total-pressure loss
is wall friction (Darcy-type integral over the area profile) plus a gradual-expansion Borda-Carnot
term (Idelchik / Seddon & Goldsmith "Intake Aerodynamics" ch. 4; Mattingly ch. 10). Terminal-shock
position follows from the isentropic area-ratio solution (Anderson "Modern Compressible Flow"
sec. 5, normal shock in a nozzle) and is cross-checked against sonicrc.cfd.quasi1d. SI units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from sonicrc.cfd.quasi1d import solve_duct
from sonicrc.core.constants import GAMMA
from sonicrc.core.gasdynamics import (
    area_ratio,
    isentropic_p_ratio,
    mach_from_area_ratio,
    normal_shock,
)

CF_INTERNAL = 0.004  # turbulent internal skin-friction coefficient [-]
KE_EXPANSION = 0.25  # gradual-expansion loss factor on (1 - A1/A2)^2 [-]


@dataclass(frozen=True)
class Diffuser:
    """Conical subsonic diffuser: throat area [m^2], face area [m^2], length [m]."""

    throat_area: float
    face_area: float
    length: float

    def __post_init__(self) -> None:
        if self.throat_area <= 0.0 or self.length <= 0.0:
            raise ValueError("throat_area and length must be positive")
        if self.face_area < self.throat_area:
            raise ValueError("face_area must be >= throat_area")

    @classmethod
    def conical(
        cls, throat_area: float, area_ratio: float = 2.0, half_angle: float = math.radians(7.0)
    ) -> Diffuser:
        """Diffuser of given face/throat area ratio and wall half-angle [rad]."""
        if area_ratio < 1.0 or half_angle <= 0.0:
            raise ValueError("area_ratio must be >= 1 and half_angle > 0")
        r_th = math.sqrt(throat_area / math.pi)
        length = r_th * (math.sqrt(area_ratio) - 1.0) / math.tan(half_angle)
        return cls(throat_area, throat_area * area_ratio, max(length, 1e-6))

    @property
    def area_ratio(self) -> float:
        """Face-to-throat area ratio [-]."""
        return self.face_area / self.throat_area

    def area(self, x: float | np.ndarray) -> np.ndarray:
        """Cross-section area A(x) [m^2] (linear radius growth)."""
        s = (math.sqrt(self.area_ratio) - 1.0) * np.asarray(x, dtype=np.float64) / self.length
        return np.asarray(self.throat_area * (1.0 + s) ** 2, dtype=np.float64)

    def x_of_area(self, a: float) -> float:
        """Station x [m] where the area equals a (throat <= a <= face)."""
        if a < self.throat_area * (1 - 1e-12) or a > self.face_area * (1 + 1e-12):
            raise ValueError("area outside the diffuser")
        rr = math.sqrt(a / self.throat_area) - 1.0
        k = math.sqrt(self.area_ratio) - 1.0
        return 0.0 if k <= 0.0 else float(rr / k * self.length)


def friction_loss_coefficient(d: Diffuser, cf: float = CF_INTERNAL, n: int = 101) -> float:
    """Friction loss dp0/q_throat [-] = int 4 cf/D(x) (A_th/A(x))^2 dx (incompressible q)."""
    x = np.linspace(0.0, d.length, n)
    a = d.area(x)
    dia = np.sqrt(4.0 * a / math.pi)
    integrand = 4.0 * cf / dia * (d.throat_area / a) ** 2
    return float(np.trapezoid(integrand, x))


def expansion_loss_coefficient(d: Diffuser, ke: float = KE_EXPANSION) -> float:
    """Gradual-expansion loss dp0/q_throat [-] = ke (1 - A_th/A_face)^2."""
    return ke * (1.0 - d.throat_area / d.face_area) ** 2


def diffuser_recovery(
    d: Diffuser, mach_throat: float, cf: float = CF_INTERNAL, ke: float = KE_EXPANSION
) -> float:
    """Diffuser total-pressure recovery p0_face/p0_throat [-] for throat Mach <= 1."""
    zeta = friction_loss_coefficient(d, cf) + expansion_loss_coefficient(d, ke)
    q_over_p0 = 0.5 * GAMMA * mach_throat**2 * float(isentropic_p_ratio(mach_throat))
    return max(1.0 - zeta * q_over_p0, 0.05)


# ----------------------------------------------------------------------------- terminal shock
def shock_mach_max(d: Diffuser) -> float:
    """Shock Mach when the terminal shock sits at the engine face (isentropic from M = 1) [-]."""
    return mach_from_area_ratio(max(d.area_ratio, 1.0), True)


def shock_position(d: Diffuser, shock_mach: float) -> float:
    """Station x [m] of a normal shock of pre-shock Mach ``shock_mach`` (choked throat)."""
    if shock_mach < 1.0:
        raise ValueError("shock_mach must be >= 1")
    a_s = min(d.throat_area * float(area_ratio(shock_mach)), d.face_area)
    return d.x_of_area(a_s)


def face_state_with_shock(d: Diffuser, p0: float, shock_mach: float) -> tuple[float, float, float]:
    """(static p, total p0, Mach) at the face for a shock of Mach ``shock_mach`` [Pa, Pa, -]."""
    ns = normal_shock(max(shock_mach, 1.0))
    a_s = min(d.throat_area * float(area_ratio(shock_mach)), d.face_area)
    a_star2 = a_s / float(area_ratio(ns.mach2))
    m_face = mach_from_area_ratio(max(d.face_area / a_star2, 1.0), False)
    p0_face = p0 * ns.p02_p01
    return p0_face * float(isentropic_p_ratio(m_face)), p0_face, m_face


def critical_back_pressure(d: Diffuser, p0: float) -> float:
    """Highest back pressure [Pa] with a choked throat (shock at the throat, M_s = 1)."""
    return face_state_with_shock(d, p0, 1.0)[0]


def shock_mach_from_back_pressure(d: Diffuser, p0: float, p_back: float) -> float | None:
    """Pre-shock Mach for face static pressure p_back [Pa]; None if no shock fits.

    None means p_back is above critical (subcritical: no choked throat) or below the pressure
    for a shock at the face (shock swallowed/unstart).
    """
    m_hi = shock_mach_max(d)
    p_hi = critical_back_pressure(d, p0)
    p_lo = face_state_with_shock(d, p0, m_hi)[0]
    if p_back > p_hi or p_back < p_lo:
        return None
    if p_back >= p_hi * (1 - 1e-12):
        return 1.0
    return float(
        brentq(lambda m: face_state_with_shock(d, p0, m)[0] - p_back, 1.0, m_hi, xtol=1e-12)
    )


def shock_position_from_back_pressure(d: Diffuser, p0: float, p_back: float) -> float | None:
    """Terminal-shock station x [m] from face static pressure (area-ratio solution)."""
    m = shock_mach_from_back_pressure(d, p0, p_back)
    return None if m is None else shock_position(d, m)


def shock_position_cfd(
    d: Diffuser, p0: float, t0: float, p_back: float, n: int = 240
) -> tuple[float, bool]:
    """Shock station x [m] (from the throat) and converged flag, sonicrc quasi-1D Euler.

    A cosine contraction (inlet area 2.5 A_throat, length L/2) feeds the throat so the inflow
    boundary stays subsonic; the shock is the steepest pressure rise in the diffuser.
    """
    xc = np.linspace(-0.5 * d.length, 0.0, n // 4 + 1)
    phase = np.pi * (xc + 0.5 * d.length) / (0.5 * d.length)
    ac = d.throat_area * (1.0 + 0.75 * (1.0 + np.cos(phase)))
    xd = np.linspace(0.0, d.length, n + 1)
    xf = np.concatenate((xc[:-1], xd))
    af = np.concatenate((ac[:-1], d.area(xd)))
    sol = solve_duct(xf, af, p0, t0, p_back=p_back)
    dp = np.diff(sol.p)
    dp[sol.x[:-1] < 0.0] = 0.0
    i = int(np.argmax(dp))
    return float(0.5 * (sol.x[i] + sol.x[i + 1])), bool(sol.converged)
