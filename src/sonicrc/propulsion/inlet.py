"""Pitot (normal-shock) inlet model: recovery, mass-flow ratio and spillage (additive) drag.

Method: one-dimensional capture-plane momentum balance on the external stream tube
(Seddon & Goldsmith, "Intake Aerodynamics", ch. 2; Mattingly, "Elements of Propulsion",
ch. 10): additive drag D_add = (p_c - p_inf) A_c + mdot (V_c - V_inf), the stream-tube
pressure force between the free-stream area A_0 and the capture area A_c. The capture-plane
state is isentropic from the (shock-recovered) total pressure with the engine mass flow
passing through A_c. Zero when the inlet swallows all of the stream tube (A_0 >= A_c).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import GAMMA, R_AIR
from sonicrc.core.gasdynamics import (
    isentropic_p_ratio,
    isentropic_t_ratio,
    mach_from_area_ratio,
    pitot_recovery,
)


@dataclass(frozen=True)
class InletResult:
    """Pitot inlet performance at one flight condition (SI)."""

    recovery: float  # total-pressure recovery p0_face / p0_freestream [-]
    mass_flow_ratio: float  # A_0 / A_capture [-], capped at 1
    spillage_drag_N: float  # additive (spillage) drag [N]
    capture_streamtube_area: float  # free-stream stream-tube area A_0 [m^2]


def _freestream_flux(cond: FlightCondition) -> float:
    """Free-stream mass flux rho V [kg/(m^2 s)]."""
    if cond.mach <= 0.0:
        raise ValueError("inlet capture requires mach > 0")
    return float(cond.atm.rho) * cond.V


def ideal_capture_area(cond: FlightCondition, engine_mass_flow: float) -> float:
    """Stream-tube area A_0 = mdot / (rho V) [m^2] the engine demands from the free stream."""
    return engine_mass_flow / _freestream_flux(cond)


def pitot_inlet(cond: FlightCondition, capture_area: float, engine_mass_flow: float) -> InletResult:
    """Pitot inlet performance for capture area [m^2] and engine mass flow [kg/s]."""
    if capture_area <= 0.0 or engine_mass_flow <= 0.0:
        raise ValueError("capture_area and engine_mass_flow must be positive")
    g = GAMMA
    recovery = pitot_recovery(cond.mach)
    a0 = ideal_capture_area(cond, engine_mass_flow)
    if a0 >= capture_area:  # inlet-limited: whole capture area is used, nothing spills
        return InletResult(recovery, 1.0, 0.0, capture_area)

    # Capture-plane state: subsonic isentropic flow at total (p0t, T0) passing mdot through A_c.
    p0t = recovery * cond.p0
    flux_star = (
        p0t
        * math.sqrt(g / (R_AIR * cond.T0))
        * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    )
    a_star = engine_mass_flow / flux_star
    m_c = mach_from_area_ratio(max(capture_area / a_star, 1.0), False, g)
    p_c = p0t * float(isentropic_p_ratio(m_c, g))
    v_c = m_c * math.sqrt(g * R_AIR * cond.T0 * float(isentropic_t_ratio(m_c, g)))
    p_inf = float(cond.atm.p)
    drag = (p_c - p_inf) * capture_area + engine_mass_flow * (v_c - cond.V)
    return InletResult(recovery, a0 / capture_area, max(drag, 0.0), a0)
