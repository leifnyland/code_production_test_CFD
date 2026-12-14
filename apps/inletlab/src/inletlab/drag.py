"""Inlet drag terms: additive (pre-entry) drag, lip suction, cowl friction and pressure drag.

Additive drag is the streamtube momentum balance D = (p_c - p_inf) A_c + mdot (V_c - V_0)
(Seddon & Goldsmith ch. 2; Mattingly sec. 10.x): zero when the capture streamtube is undisturbed
(MFR = 1, no external compression). Cowl skin friction uses the Schlichting turbulent flat-plate
cf with a compressibility factor; cowl pressure drag uses Newtonian 2 sin^2(delta). SI units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import GAMMA, R_AIR
from sonicrc.core.gasdynamics import isentropic_p_ratio, isentropic_t_ratio


@dataclass(frozen=True)
class DragBreakdown:
    """Installation drag terms [N]."""

    additive_N: float  # pre-entry streamtube momentum drag (signed)
    lip_suction_N: float  # forward force recovered on the cowl lip
    cowl_friction_N: float
    cowl_pressure_N: float

    @property
    def spillage_N(self) -> float:
        """Net pre-entry (spillage) drag after lip suction, floored at zero [N]."""
        return max(self.additive_N - self.lip_suction_N, 0.0)

    @property
    def total_N(self) -> float:
        """Total installation drag subtracted from net thrust [N]."""
        return self.spillage_N + self.cowl_friction_N + self.cowl_pressure_N


def additive_drag(
    cond: FlightCondition,
    capture_area: float,
    mass_flow: float,
    p0_entry: float,
    mach_entry: float,
) -> float:
    """Additive drag [N] from the capture-plane state (total p0_entry [Pa], Mach mach_entry).

    Freestream static p and velocity come from ``cond``; total temperature is the free-stream T0.
    """
    p_c = p0_entry * float(isentropic_p_ratio(mach_entry))
    t_c = cond.T0 * float(isentropic_t_ratio(mach_entry))
    v_c = mach_entry * math.sqrt(GAMMA * R_AIR * t_c)
    return (p_c - float(cond.atm.p)) * capture_area + mass_flow * (v_c - cond.V)


LIP_BLUNTNESS_SCALE: float = 0.02  # lip radius / capture radius for 63% suction recovery
LIP_FADE_FULL_MACH: float = 0.9  # suction fully available up to here (matches sonicrc buildup)
LIP_FADE_ZERO_MACH: float = 1.1  # detached bow shock: no suction from here


def lip_suction_fraction(lip_bluntness: float, mach: float) -> float:
    """Fraction [-] of positive additive drag recovered as lip suction.

    Seddon & Goldsmith ch. 4 / ESDU: a round lip sustains the leading-edge suction peak so the
    additive drag is recovered (eta -> 1 as lip_bluntness = r_lip/R_capture grows, eta = 1 -
    exp(-h/0.02), an engineering fit: sharp ~0.005 -> 0.22, RC default 0.03 -> 0.78); a sharp
    lip separates and the unrecovered part (1 - eta) stays as pre-entry drag. Static limit: round
    lip -> eta 1 -> installed static thrust = net thrust; MFR = 1 -> additive 0 -> no credit.
    Fades linearly to zero between M 0.9 and 1.1.
    """
    if lip_bluntness < 0.0:
        raise ValueError("lip_bluntness must be >= 0")
    eta = 1.0 - math.exp(-lip_bluntness / LIP_BLUNTNESS_SCALE)
    t = (LIP_FADE_ZERO_MACH - mach) / (LIP_FADE_ZERO_MACH - LIP_FADE_FULL_MACH)
    return eta * min(max(t, 0.0), 1.0)


def lip_suction(additive_N: float, fraction: float) -> float:
    """Lip suction [N] recovering ``fraction`` (0..1) of positive additive drag."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    return fraction * max(additive_N, 0.0)


def cowl_friction_drag(cond: FlightCondition, wetted_area: float, length: float) -> float:
    """Cowl skin-friction drag [N]: cf q S, Schlichting cf = 0.455/log10(Re)^2.58, compressible."""
    if cond.mach <= 0.0 or wetted_area <= 0.0:
        return 0.0
    re = max(cond.reynolds_per_m * length, 1e4)
    cf = 0.455 / math.log10(re) ** 2.58 / (1.0 + 0.144 * cond.mach**2) ** 0.65
    return cf * cond.q * wetted_area


def cowl_pressure_drag(cond: FlightCondition, projected_area: float, lip_angle: float) -> float:
    """Cowl wave drag [N] on the projected annulus (supersonic only): q 2 sin^2(delta) A."""
    if cond.mach <= 1.0 or projected_area <= 0.0:
        return 0.0
    return cond.q * 2.0 * math.sin(lip_angle) ** 2 * projected_area


def cowl_drag_breakdown(
    cond: FlightCondition,
    additive_N: float,
    capture_area: float,
    cowl_max_area: float,
    lip_suction_fraction: float = 0.0,
    lip_angle: float = math.radians(8.0),
) -> DragBreakdown:
    """Assemble drag terms for a cowl of maximum area [m^2], length 1.5 max diameter."""
    d_max = math.sqrt(4.0 * cowl_max_area / math.pi)
    length = 1.5 * d_max
    wetted = math.pi * d_max * length
    return DragBreakdown(
        additive_N=additive_N,
        lip_suction_N=lip_suction(additive_N, lip_suction_fraction),
        cowl_friction_N=cowl_friction_drag(cond, wetted, length),
        cowl_pressure_N=cowl_pressure_drag(cond, max(cowl_max_area - capture_area, 0.0), lip_angle),
    )
